"""Simulated Handwriting and Progressive Stroke Rendering Module.

Converts grounded annotation steps into realistic handwriting trajectories (lines,
underlines, highlights, boxes, arrows, checkmarks, and mathematical equations).
Generates organic pen micro-jitter, variable stroke weights, and supports progressive
reveal animation from progress = 0.0 to 1.0 with pen-tip tracking.
"""

from dataclasses import dataclass, field
import math
import os
from pathlib import Path
import random
import re
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from src.config import config
from src.layout_grounder import GroundedStep, PixelBox

# Candidate handwriting fonts across operating systems (macOS, Linux, Windows)
HANDWRITING_FONT_CANDIDATES = [
    # macOS
    "/System/Library/Fonts/Supplemental/ChalkboardSE.ttc",
    "/System/Library/Fonts/Supplemental/Comic Sans MS.ttf",
    "/System/Library/Fonts/Supplemental/Bradley Hand Bold.ttf",
    "/Library/Fonts/Arial Unicode.ttf",
    "/System/Library/Fonts/Supplemental/Arial.ttf",
    # Linux / Debian / Ubuntu
    "/usr/share/fonts/truetype/comic-neue/ComicNeue-Regular.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/freefont/FreeSans.ttf",
    # Windows
    "C:/Windows/Fonts/comic.ttf",
    "C:/Windows/Fonts/segoepr.ttf",
]


_SUBSCRIPT_MAP = str.maketrans("0123456789+-=()", "₀₁₂₃₄₅₆₇₈₉₊₋₌₍₎")
_SUPERSCRIPT_MAP = str.maketrans("0123456789+-=()", "⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻⁼⁽⁾")
_SUBSCRIPT_REVERSE = {
    "₀": "0", "₁": "1", "₂": "2", "₃": "3", "₄": "4",
    "₅": "5", "₆": "6", "₇": "7", "₈": "8", "₉": "9",
    "₊": "+", "₋": "-", "₌": "=", "₍": "(", "₎": ")",
}
_MISSING_SYMBOL_ASCII = {
    "×": "x",
    "·": "*",
    "÷": "/",
    "−": "-",
    "≤": "<=",
    "≥": ">=",
    "≠": "!=",
    "≈": "~",
    "→": "->",
    "⇒": "=>",
    "√": "sqrt",
    "²": "^2",
    "³": "^3",
}


def normalize_math_text(text: str) -> str:
    """Convert raw LaTeX expressions into clean, readable Unicode math notation."""
    if not text:
        return ""

    s = text.strip()
    # Remove $ math delimiters and \left / \right sizing tokens
    s = s.replace("$", "")
    s = re.sub(r"\\(left|right)\b", "", s)
    s = re.sub(r"\\text\{([^{}]*)\}", r"\1", s)
    s = re.sub(r"\\mathrm\{([^{}]*)\}", r"\1", s)

    # Replace common math operators and Greek symbols
    replacements = {
        r"\times": "×",
        r"\cdot": "·",
        r"\div": "÷",
        r"\pm": "±",
        r"\leq": "≤",
        r"\geq": "≥",
        r"\neq": "≠",
        r"\approx": "≈",
        r"\infty": "∞",
        r"\pi": "π",
        r"\theta": "θ",
        r"\alpha": "α",
        r"\beta": "β",
        r"\gamma": "γ",
        r"\Delta": "Δ",
        r"\delta": "δ",
        r"\rightarrow": "→",
        r"\implies": "⇒",
    }
    for latex_tok, uni_tok in replacements.items():
        s = s.replace(latex_tok, uni_tok)

    # Iteratively convert \frac{a}{b} -> (a)/(b) or a/b for simple tokens
    for _ in range(4):
        new_s = re.sub(
            r"\\frac\{([^{}]+)\}\{([^{}]+)\}",
            lambda m: f"{m.group(1)}/{m.group(2)}"
            if len(m.group(1)) <= 3 and len(m.group(2)) <= 3 and " " not in m.group(1) and " " not in m.group(2)
            else f"({m.group(1)})/({m.group(2)})",
            s,
        )
        if new_s == s:
            break
        s = new_s

    # Iteratively convert \sqrt{...} -> √(...) or √x
    for _ in range(4):
        new_s = re.sub(
            r"\\sqrt\{([^{}]+)\}",
            lambda m: f"√{m.group(1)}"
            if re.fullmatch(r"[A-Za-z0-9.]+", m.group(1).strip())
            else f"√({m.group(1)})",
            s,
        )
        if new_s == s:
            break
        s = new_s
    s = s.replace(r"\sqrt", "√")

    # Convert braced and unbraced subscripts: x_{12} -> x₁₂, x_1 -> x₁
    s = re.sub(r"_\{([0-9+-=()]+)\}", lambda m: m.group(1).translate(_SUBSCRIPT_MAP), s)
    s = re.sub(r"_([0-9])", lambda m: m.group(1).translate(_SUBSCRIPT_MAP), s)

    # Convert braced and unbraced superscripts: x^{2} -> x², x^2 -> x²
    s = re.sub(r"\^\{([0-9+-=()]+)\}", lambda m: m.group(1).translate(_SUPERSCRIPT_MAP), s)
    s = re.sub(r"\^([0-9])", lambda m: m.group(1).translate(_SUPERSCRIPT_MAP), s)

    # Strip any remaining stray braces and collapse extra spaces
    s = s.replace("{", "").replace("}", "")
    s = re.sub(r"\s{2,}", " ", s).strip()
    return s


_FONT_CACHE: Dict[Tuple[str, int], ImageFont.ImageFont] = {}
_NOTDEF_CACHE: Dict[Tuple[str, int], bytes] = {}


def _load_font_cached(path: str, size: int) -> Optional[ImageFont.ImageFont]:
    key = (path, size)
    if key in _FONT_CACHE:
        return _FONT_CACHE[key]
    if os.path.exists(path):
        try:
            f = ImageFont.truetype(path, size)
            _FONT_CACHE[key] = f
            return f
        except Exception:
            return None
    return None


def _font_supports_char(font: ImageFont.ImageFont, path: str, size: int, ch: str) -> bool:
    """Return True if font actually contains a non-.notdef glyph for ch."""
    if not ch or ch.isspace():
        return True
    try:
        key = (path, size)
        if key not in _NOTDEF_CACHE:
            _NOTDEF_CACHE[key] = bytes(font.getmask("\uffff"))
        return bytes(font.getmask(ch)) != _NOTDEF_CACHE[key]
    except Exception:
        return True


def get_handwriting_font(size: int = 28) -> ImageFont.ImageFont:
    """Load the highest-quality available handwriting/teacher font, with safe fallbacks."""
    for candidate in HANDWRITING_FONT_CANDIDATES:
        f = _load_font_cached(candidate, size)
        if f is not None:
            return f
    try:
        return ImageFont.load_default()
    except Exception:
        return None


def resolve_glyph(ch: str, base_size: int) -> Tuple[str, int, float, ImageFont.ImageFont]:
    """Resolve a character to a safe glyph, font size, y-offset, and font that supports it.

    Unicode subscripts (₁, ₂, ...) are rendered as smaller, lowered characters in the
    primary handwriting font so missing-glyph boxes (□) never appear.
    """
    y_offset = 0.0
    target_size = base_size
    display_ch = ch

    if ch in _SUBSCRIPT_REVERSE:
        display_ch = _SUBSCRIPT_REVERSE[ch]
        target_size = max(12, int(round(base_size * 0.65)))
        y_offset = float(base_size) * 0.34

    # Try primary handwriting font first, then fallback fonts that support this glyph
    for candidate in HANDWRITING_FONT_CANDIDATES:
        f = _load_font_cached(candidate, target_size)
        if f is not None and _font_supports_char(f, candidate, target_size, display_ch):
            return display_ch, target_size, y_offset, f

    # If no font has the special symbol, fall back to clean ASCII equivalent
    ascii_fb = _MISSING_SYMBOL_ASCII.get(display_ch, display_ch)
    return ascii_fb, target_size, y_offset, get_handwriting_font(target_size)


def hex_to_rgba(hex_code: str, alpha: int = 255) -> Tuple[int, int, int, int]:
    """Convert hex string (e.g., '#1E88E5' or '1E88E5') to RGBA tuple."""
    cleaned = hex_code.strip().lstrip("#")
    if len(cleaned) == 3:
        cleaned = "".join(c * 2 for c in cleaned)
    if len(cleaned) == 6:
        r = int(cleaned[0:2], 16)
        g = int(cleaned[2:4], 16)
        b = int(cleaned[4:6], 16)
        return (r, g, b, alpha)
    # Default Physics Wallah blue
    return (30, 136, 229, alpha)


@dataclass
class StrokePath:
    """A single continuous pen stroke defined as an ordered sequence of 2D points."""

    points: List[Tuple[float, float]]
    color: Tuple[int, int, int, int]  # RGBA
    stroke_width: float = 3.0
    is_highlight: bool = False
    order_index: int = 0
    step_id: int = 1
    total_length: float = 0.0

    def __post_init__(self) -> None:
        """Compute cumulative Euclidean length of the stroke."""
        if self.total_length == 0.0 and len(self.points) > 1:
            length = 0.0
            for i in range(len(self.points) - 1):
                p1 = self.points[i]
                p2 = self.points[i + 1]
                length += math.hypot(p2[0] - p1[0], p2[1] - p1[1])
            self.total_length = max(1.0, length)


def apply_subtle_tilt(
    points: List[Tuple[float, float]],
    anchor_x: float,
    anchor_y: float,
    tilt_deg: float = 0.0,
) -> List[Tuple[float, float]]:
    """Rotate stroke points gently around (anchor_x, anchor_y) by a clamped tilt angle."""
    clamped_deg = max(-6.0, min(6.0, float(tilt_deg)))
    if abs(clamped_deg) < 1e-3 or not points:
        return points
    rad = math.radians(clamped_deg)
    cos_a = math.cos(rad)
    sin_a = math.sin(rad)
    tilted: List[Tuple[float, float]] = []
    for px, py in points:
        dx = px - anchor_x
        dy = py - anchor_y
        rx = anchor_x + (dx * cos_a - dy * sin_a)
        ry = anchor_y + (dx * sin_a + dy * cos_a)
        tilted.append((round(rx, 1), round(ry, 1)))
    return tilted


@dataclass
class HandwrittenTextElement:
    """A line of handwritten text/equations with character timing and geometry."""

    text: str
    x: float
    y: float
    font_size: int
    color: Tuple[int, int, int, int]
    tilt_deg: float = 0.0
    char_positions: List[Tuple[str, float, float, float]] = field(default_factory=list)
    char_fonts: List[ImageFont.ImageFont] = field(default_factory=list)
    total_chars: int = 0
    rendered_width: float = 0.0

    def __post_init__(self) -> None:
        curr_x = self.x
        self.char_positions = []
        self.char_fonts = []
        rng = random.Random(hash(self.text) & 0xFFFF)
        clamped_tilt = max(-6.0, min(6.0, float(self.tilt_deg)))
        slope = math.tan(math.radians(clamped_tilt))

        for ch in self.text:
            disp_ch, ch_size, y_off, ch_font = resolve_glyph(ch, self.font_size)
            try:
                bbox = ch_font.getbbox(disp_ch)
                ch_w = max(8.0 if ch in _SUBSCRIPT_REVERSE else 10.0, float(bbox[2] - bbox[0])) if bbox else 14.0
            except Exception:
                ch_w = 14.0
            tilt_y = (curr_x - self.x) * slope
            self.char_positions.append((disp_ch, curr_x, self.y + y_off + tilt_y, ch_w))
            self.char_fonts.append(ch_font)
            curr_x += ch_w + 1.0 + rng.uniform(-0.3, 0.4)

        self.total_chars = len(self.char_positions)
        self.rendered_width = max(0.0, curr_x - self.x)


@dataclass
class StepHandwritingPayload:
    """Complete collection of stroke paths and text elements for an explanation step."""

    step_id: int
    intent: str
    stroke_paths: List[StrokePath] = field(default_factory=list)
    text_elements: List[HandwrittenTextElement] = field(default_factory=list)
    pixel_box: Optional[PixelBox] = None


def generate_organic_line_points(
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    jitter_strength: float = 0.2,
    num_points: int = 30,
    seed: int = 42,
) -> List[Tuple[float, float]]:
    """Generate points along a line with natural teacher-whiteboard hand jitter."""
    rng = random.Random(seed)
    dx = x2 - x1
    dy = y2 - y1
    dist = math.hypot(dx, dy)
    n = max(10, int(min(num_points, dist / 8.0)))

    # Perpendicular unit vector for hand wobble
    if dist > 0.001:
        perp_x = -dy / dist
        perp_y = dx / dist
    else:
        perp_x, perp_y = 0.0, 1.0

    points: List[Tuple[float, float]] = []
    # Subtle smooth wave component
    wave_freq = rng.uniform(1.2, 2.5)
    wave_phase = rng.uniform(0, math.pi)

    for i in range(n + 1):
        t = i / float(n)
        base_x = x1 + (t * dx)
        base_y = y1 + (t * dy)

        # Dampen wobble at start and end of stroke (pen touches down & lifts off stably)
        envelope = math.sin(t * math.pi)
        wave = math.sin(t * math.pi * wave_freq + wave_phase) * 1.8 * jitter_strength * envelope
        noise = rng.uniform(-1.0, 1.0) * jitter_strength * 1.5 * envelope

        offset = wave + noise
        pt_x = base_x + (offset * perp_x)
        pt_y = base_y + (offset * perp_y)
        points.append((round(pt_x, 1), round(pt_y, 1)))

    return points


def generate_underline_strokes(
    box: PixelBox,
    color_rgba: Tuple[int, int, int, int],
    stroke_width: float = 3.0,
    jitter: float = 0.2,
    step_id: int = 1,
) -> List[StrokePath]:
    """Generate a natural handwritten underline slightly below the text box."""
    y = float(box.y_max + 4)
    x_start = float(box.x_min - 4)
    x_end = float(box.x_max + 4)

    pts = generate_organic_line_points(
        x_start, y, x_end, y + 1.5, jitter_strength=jitter, num_points=42, seed=step_id * 17
    )
    return [
        StrokePath(
            points=pts,
            color=color_rgba,
            stroke_width=stroke_width,
            order_index=0,
            step_id=step_id,
        )
    ]


def generate_highlight_strokes(
    box: PixelBox,
    color_rgba: Tuple[int, int, int, int],
    step_id: int = 1,
    min_width: float = 28.0,
) -> List[StrokePath]:
    """Generate a semi-transparent broad highlight bar across the box."""
    y = float(box.center_y)
    x_start = float(box.x_min - 6)
    x_end = float(box.x_max + 6)

    # Use bright highlighter yellow if default blue was passed, otherwise use given color with alpha
    if color_rgba[:3] == (30, 136, 229):
        highlight_color = (255, 235, 59, 110)  # Bright yellow
    else:
        highlight_color = (color_rgba[0], color_rgba[1], color_rgba[2], 105)

    pts = generate_organic_line_points(
        x_start, y, x_end, y, jitter_strength=0.12, num_points=40, seed=step_id * 23
    )
    return [
        StrokePath(
            points=pts,
            color=highlight_color,
            stroke_width=max(min_width, float(box.h)),
            is_highlight=True,
            order_index=0,
            step_id=step_id,
        )
    ]


def generate_arrow_strokes(
    box: PixelBox,
    color_rgba: Tuple[int, int, int, int],
    stroke_width: float = 3.0,
    jitter: float = 0.2,
    step_id: int = 1,
    is_implication: bool = False,
) -> List[StrokePath]:
    """Generate a natural hand-drawn curved callout arrow or double-bar implication (=>) arrow."""
    x1 = float(box.x_min + 4)
    x2 = float(box.x_max - 4)

    if is_implication:
        # Hand-drawn double-bar implication arrow: =>
        cy = float(box.center_y)
        gap = max(4.0, stroke_width * 1.4)
        shaft_end_x = max(x1 + 12.0, x2 - 8.0)
        bar1 = generate_organic_line_points(
            x1, cy - gap, shaft_end_x, cy - gap, jitter_strength=jitter, num_points=16, seed=step_id * 31
        )
        bar2 = generate_organic_line_points(
            x1, cy + gap, shaft_end_x, cy + gap, jitter_strength=jitter, num_points=16, seed=step_id * 37
        )
        head_len = min(24.0, max(12.0, box.w * 0.28))
        wing1 = generate_organic_line_points(
            x2, cy, x2 - head_len * 0.85, cy - head_len * 0.6, jitter_strength=jitter, num_points=10, seed=step_id * 41
        )
        wing2 = generate_organic_line_points(
            x2, cy, x2 - head_len * 0.85, cy + head_len * 0.6, jitter_strength=jitter, num_points=10, seed=step_id * 43
        )
        return [
            StrokePath(points=bar1, color=color_rgba, stroke_width=stroke_width, order_index=0, step_id=step_id),
            StrokePath(points=bar2, color=color_rgba, stroke_width=stroke_width, order_index=1, step_id=step_id),
            StrokePath(points=wing1, color=color_rgba, stroke_width=stroke_width, order_index=2, step_id=step_id),
            StrokePath(points=wing2, color=color_rgba, stroke_width=stroke_width, order_index=3, step_id=step_id),
        ]

    # Curved callout or angled arrow using a quadratic Bezier curve
    is_angled = box.h > box.w * 0.45
    if is_angled:
        y1 = float(box.y_min + 4)
        y2 = float(box.y_max - 4)
        ctrl_x = x1 + (x2 - x1) * 0.35
        ctrl_y = y2 - (y2 - y1) * 0.15
    else:
        y1 = float(box.center_y)
        y2 = float(box.center_y)
        ctrl_x = (x1 + x2) / 2.0
        ctrl_y = y1 - min(14.0, max(4.0, box.w * 0.06))

    rng = random.Random(step_id * 31)
    n_pts = 24
    shaft_pts: List[Tuple[float, float]] = []
    for i in range(n_pts + 1):
        t = i / float(n_pts)
        mt = 1.0 - t
        bx = (mt * mt * x1) + (2.0 * mt * t * ctrl_x) + (t * t * x2)
        by = (mt * mt * y1) + (2.0 * mt * t * ctrl_y) + (t * t * y2)
        env = math.sin(t * math.pi)
        shaft_pts.append((
            round(bx + rng.uniform(-1.0, 1.0) * jitter * env, 1),
            round(by + rng.uniform(-1.0, 1.0) * jitter * env, 1),
        ))

    # Arrowhead tangent to the curve at t=1 (from control point to endpoint)
    head_len = min(26.0, max(12.0, math.hypot(x2 - x1, y2 - y1) * 0.25))
    angle = math.atan2(y2 - ctrl_y, x2 - ctrl_x)

    wing1_x = x2 - (head_len * math.cos(angle - math.radians(28)))
    wing1_y = y2 - (head_len * math.sin(angle - math.radians(28)))
    wing2_x = x2 - (head_len * math.cos(angle + math.radians(28)))
    wing2_y = y2 - (head_len * math.sin(angle + math.radians(28)))

    wing1_pts = generate_organic_line_points(x2, y2, wing1_x, wing1_y, jitter_strength=jitter, num_points=10, seed=step_id * 41)
    wing2_pts = generate_organic_line_points(x2, y2, wing2_x, wing2_y, jitter_strength=jitter, num_points=10, seed=step_id * 43)

    return [
        StrokePath(points=shaft_pts, color=color_rgba, stroke_width=stroke_width, order_index=0, step_id=step_id),
        StrokePath(points=wing1_pts, color=color_rgba, stroke_width=stroke_width, order_index=1, step_id=step_id),
        StrokePath(points=wing2_pts, color=color_rgba, stroke_width=stroke_width, order_index=2, step_id=step_id),
    ]


def generate_box_strokes(
    box: PixelBox,
    color_rgba: Tuple[int, int, int, int],
    stroke_width: float = 3.2,
    jitter: float = 0.2,
    step_id: int = 1,
) -> List[StrokePath]:
    """Generate four box borders with slight human corner overshooting."""
    overshoot = 5.0
    x1, y1 = float(box.x_min), float(box.y_min)
    x2, y2 = float(box.x_max), float(box.y_max)

    # Top edge (left to right)
    top = generate_organic_line_points(
        x1 - overshoot, y1, x2 + overshoot, y1, jitter_strength=jitter, seed=step_id * 41
    )
    # Right edge (top to bottom)
    right = generate_organic_line_points(
        x2, y1 - overshoot, x2, y2 + overshoot, jitter_strength=jitter, seed=step_id * 43
    )
    # Bottom edge (right to left)
    bottom = generate_organic_line_points(
        x2 + overshoot, y2, x1 - overshoot, y2, jitter_strength=jitter, seed=step_id * 47
    )
    # Left edge (bottom to top)
    left = generate_organic_line_points(
        x1, y2 + overshoot, x1, y1 - overshoot, jitter_strength=jitter, seed=step_id * 53
    )

    return [
        StrokePath(points=top, color=color_rgba, stroke_width=stroke_width, order_index=0, step_id=step_id),
        StrokePath(points=right, color=color_rgba, stroke_width=stroke_width, order_index=1, step_id=step_id),
        StrokePath(points=bottom, color=color_rgba, stroke_width=stroke_width, order_index=2, step_id=step_id),
        StrokePath(points=left, color=color_rgba, stroke_width=stroke_width, order_index=3, step_id=step_id),
    ]


def generate_checkmark_strokes(
    box: PixelBox,
    color_rgba: Tuple[int, int, int, int] = (67, 160, 71, 255),
    stroke_width: float = 3.5,
    jitter: float = 0.15,
    step_id: int = 1,
) -> List[StrokePath]:
    """Generate a clean two-stroke teacher checkmark."""
    x = float(box.x_min + 6)
    y = float(box.center_y)

    p1 = (x, y)
    p2 = (x + 10.0, y + 14.0)
    p3 = (x + 28.0, y - 18.0)

    stroke1 = generate_organic_line_points(p1[0], p1[1], p2[0], p2[1], jitter_strength=jitter, num_points=12)
    stroke2 = generate_organic_line_points(p2[0], p2[1], p3[0], p3[1], jitter_strength=jitter, num_points=18)

    return [
        StrokePath(points=stroke1, color=color_rgba, stroke_width=stroke_width, order_index=0, step_id=step_id),
        StrokePath(points=stroke2, color=color_rgba, stroke_width=stroke_width + 0.5, order_index=1, step_id=step_id),
    ]


def generate_handwriting_payload(
    grounded_step: GroundedStep,
    img_height: int = 720,
) -> StepHandwritingPayload:
    """Factory translating a GroundedStep into vector strokes and/or handwritten text elements."""
    step = grounded_step.step
    box = grounded_step.pixel_box
    style = step.stroke_style
    color_rgba = hex_to_rgba(style.color)
    scale_factor = max(1.0, float(img_height) / 720.0)
    scaled_stroke = style.stroke_width * scale_factor
    tilt_deg = max(-6.0, min(6.0, float(getattr(config, "stroke_tilt_deg", -2.2))))

    payload = StepHandwritingPayload(
        step_id=step.step_id,
        intent=step.intent,
        pixel_box=box,
    )

    if step.intent == "underline":
        underline_width = max(scaled_stroke * 1.4, config.default_underline_width * scale_factor)
        payload.stroke_paths = generate_underline_strokes(
            box=box,
            color_rgba=color_rgba,
            stroke_width=underline_width,
            jitter=max(0.15, style.handwriting_jitter),
            step_id=step.step_id,
        )
        for sp in payload.stroke_paths:
            sp.points = apply_subtle_tilt(sp.points, box.center_x, box.y_max + 4.0, tilt_deg * 0.5)

    elif step.intent == "highlight":
        payload.stroke_paths = generate_highlight_strokes(
            box=box,
            color_rgba=color_rgba,
            step_id=step.step_id,
            min_width=config.default_highlight_min_width * scale_factor,
        )

    elif step.intent == "arrow":
        arrow_label = (step.text_or_equation or "").strip()
        is_implication = arrow_label in ("=>", "⇒", "implies")
        payload.stroke_paths = generate_arrow_strokes(
            box=box,
            color_rgba=color_rgba,
            stroke_width=scaled_stroke,
            jitter=style.handwriting_jitter,
            step_id=step.step_id,
            is_implication=is_implication,
        )
        for sp in payload.stroke_paths:
            sp.points = apply_subtle_tilt(sp.points, box.center_x, box.center_y, tilt_deg)
        # Render callout label near the arrow if a short value/root label was provided
        if arrow_label and not is_implication:
            label_text = normalize_math_text(arrow_label)
            label_size = max(24, min(44, int(round(img_height * 0.030))))
            label_elem = HandwrittenTextElement(
                text=label_text,
                x=float(min(box.x_max - 80, box.x_min + max(10, int(box.w * 0.55)))),
                y=float(max(box.y_min, box.y_max - label_size - 4)),
                font_size=label_size,
                color=color_rgba,
                tilt_deg=tilt_deg,
            )
            payload.text_elements.append(label_elem)

    elif step.intent == "box":
        payload.stroke_paths = generate_box_strokes(
            box=box,
            color_rgba=color_rgba,
            stroke_width=scaled_stroke,
            jitter=style.handwriting_jitter,
            step_id=step.step_id,
        )
        for sp in payload.stroke_paths:
            sp.points = apply_subtle_tilt(sp.points, box.center_x, box.center_y, tilt_deg * 0.65)

    elif step.intent == "checkmark":
        payload.stroke_paths = generate_checkmark_strokes(
            box=box,
            color_rgba=color_rgba,
            stroke_width=max(scaled_stroke, 4.0 * scale_factor),
            jitter=style.handwriting_jitter,
            step_id=step.step_id,
        )

    elif step.intent in ("equation", "note"):
        raw_text = step.text_or_equation or step.spoken_summary
        text = normalize_math_text(raw_text)
        # Scale font size proportionally to image height so solution text is crisp and readable
        font_size = max(30, min(60, int(round(img_height * 0.040))))
        if len(text) > 36:
            font_size = max(24, int(round(font_size * 0.86)))
        if len(text) > 56:
            font_size = max(22, int(round(font_size * 0.84)))

        avail_w = max(160.0, float(box.w - 16))
        min_readable = max(22, int(round(img_height * 0.025)))

        # Shrink down to min_readable first before wrapping
        while font_size > min_readable:
            elem_test = HandwrittenTextElement(
                text=text,
                x=float(box.x_min + 6),
                y=float(box.y_min + 6),
                font_size=font_size,
                color=color_rgba,
            )
            if elem_test.rendered_width <= avail_w:
                break
            font_size -= 2

        # Wrap into multiple clean lines if still wider than avail_w
        lines: List[str] = []
        probe = HandwrittenTextElement(text=text, x=float(box.x_min + 6), y=float(box.y_min + 6), font_size=font_size, color=color_rgba)
        if probe.rendered_width <= avail_w:
            lines = [text]
        else:
            words = text.split(" ")
            curr_line = ""
            for w in words:
                candidate = f"{curr_line} {w}".strip() if curr_line else w
                cand_elem = HandwrittenTextElement(
                    text=candidate,
                    x=float(box.x_min + 6),
                    y=float(box.y_min + 6),
                    font_size=font_size,
                    color=color_rgba,
                )
                if cand_elem.rendered_width <= avail_w or not curr_line:
                    curr_line = candidate
                else:
                    lines.append(curr_line)
                    curr_line = w
            if curr_line:
                lines.append(curr_line)

        line_step_y = max(font_size + 8, int(round(font_size * 1.25)))
        for line_idx, line_text in enumerate(lines):
            text_elem = HandwrittenTextElement(
                text=line_text,
                x=float(box.x_min + 6),
                y=float(box.y_min + 6 + (line_idx * line_step_y)),
                font_size=font_size,
                color=color_rgba,
                tilt_deg=tilt_deg,
            )
            payload.text_elements.append(text_elem)

    return payload


def draw_pen_tip_indicator(
    draw: ImageDraw.ImageDraw,
    x: float,
    y: float,
    pen_color: Tuple[int, int, int, int] = (30, 136, 229, 255),
    size: float = 6.0,
) -> None:
    """Draw a subtle, professional teacher stylus/pen-tip marker at active pen coordinates."""
    # Outer gentle glow
    draw.ellipse(
        [x - size - 2, y - size - 2, x + size + 2, y + size + 2],
        fill=(220, 220, 220, 120),
        outline=(150, 150, 150, 180),
        width=1,
    )
    # Inner vibrant core matching active pen color
    draw.ellipse(
        [x - size, y - size, x + size, y + size],
        fill=pen_color[:3] + (255,),
        outline=(255, 255, 255, 240),
        width=1,
    )


def render_strokes_at_progress(
    base_image: Image.Image,
    payloads: List[StepHandwritingPayload],
    active_step_id: int,
    step_progress: float,
    show_pen_tip: bool = True,
    step_progress_map: Optional[Dict[int, float]] = None,
) -> Image.Image:
    """Render handwriting annotations onto base_image.

    - Prior steps (step_id < active_step_id) are rendered at 100% completion.
    - The active step (step_id == active_step_id) is revealed progressively (0.0 to 1.0).
    - Future steps (step_id > active_step_id) are hidden.
    - When `step_progress_map` is provided, exact per-step reveal fractions [0.0, 1.0]
      from the timeline synchronizer are used directly.
    - If show_pen_tip is True and 0.0 < step_progress < 1.0, draws a pen tip at the active pen position.

    Args:
        base_image: Original question image (RGB or RGBA).
        payloads: List of StepHandwritingPayload for all steps.
        active_step_id: Currently animating step ID.
        step_progress: Fractional reveal for active step [0.0, 1.0].
        show_pen_tip: Whether to draw the pen nib indicator during writing.
        step_progress_map: Optional mapping of step_id -> exact progress [0.0, 1.0].

    Returns:
        New PIL.Image with rendered annotations.
    """
    canvas = base_image.convert("RGBA").copy()
    overlay = Image.new("RGBA", canvas.size, (255, 255, 255, 0))
    draw_overlay = ImageDraw.Draw(overlay)

    pen_tip_pos: Optional[Tuple[float, float]] = None
    pen_tip_color: Tuple[int, int, int, int] = (30, 136, 229, 255)

    for payload in payloads:
        # Determine effective progress for this step
        if step_progress_map is not None:
            prog = max(0.0, min(1.0, float(step_progress_map.get(payload.step_id, 0.0))))
        elif payload.step_id < active_step_id:
            prog = 1.0
        elif payload.step_id == active_step_id:
            prog = max(0.0, min(1.0, float(step_progress)))
        else:
            prog = 0.0

        if prog <= 0.0:
            continue

        # 1. Render Vector Stroke Paths
        if payload.stroke_paths:
            total_paths_len = sum(sp.total_length for sp in payload.stroke_paths)
            target_distance = prog * total_paths_len
            accum_dist = 0.0

            for sp in payload.stroke_paths:
                if len(sp.points) < 2:
                    continue

                if accum_dist + sp.total_length <= target_distance:
                    # Stroke fully drawn
                    draw_overlay.line(sp.points, fill=sp.color, width=int(round(sp.stroke_width)))
                    accum_dist += sp.total_length
                    if payload.step_id == active_step_id:
                        pen_tip_pos = sp.points[-1]
                        pen_tip_color = sp.color
                elif accum_dist < target_distance:
                    # Stroke partially drawn
                    remaining = target_distance - accum_dist
                    curr_len = 0.0
                    sub_pts = [sp.points[0]]

                    for j in range(len(sp.points) - 1):
                        p1 = sp.points[j]
                        p2 = sp.points[j + 1]
                        seg_len = math.hypot(p2[0] - p1[0], p2[1] - p1[1])
                        if curr_len + seg_len <= remaining:
                            sub_pts.append(p2)
                            curr_len += seg_len
                        else:
                            # Interpolate the fractional segment
                            seg_frac = (remaining - curr_len) / max(0.001, seg_len)
                            interp_x = p1[0] + seg_frac * (p2[0] - p1[0])
                            interp_y = p1[1] + seg_frac * (p2[1] - p1[1])
                            sub_pts.append((interp_x, interp_y))
                            break

                    if len(sub_pts) >= 2:
                        draw_overlay.line(sub_pts, fill=sp.color, width=int(round(sp.stroke_width)))
                    accum_dist = target_distance
                    if payload.step_id == active_step_id and sub_pts:
                        pen_tip_pos = sub_pts[-1]
                        pen_tip_color = sp.color
                    break

        # 2. Render Handwritten Text Elements (supports multi-line wrapped equations)
        total_step_chars = sum(elem.total_chars for elem in payload.text_elements)
        chars_budget = int(math.ceil(total_step_chars * prog)) if total_step_chars > 0 else 0
        chars_drawn_so_far = 0

        for elem in payload.text_elements:
            if not elem.char_positions or chars_drawn_so_far >= chars_budget:
                continue

            take = min(elem.total_chars, chars_budget - chars_drawn_so_far)
            chars_to_render = elem.char_positions[:take]
            fallback_font = get_handwriting_font(elem.font_size)

            for idx, (ch, ch_x, ch_y, ch_w) in enumerate(chars_to_render):
                # Add natural smooth baseline wave + subtle per-character hand wobble
                rng = random.Random(payload.step_id * 1000 + chars_drawn_so_far + idx)
                wobble_scale = max(1.0, elem.font_size / 30.0)
                baseline_wave = math.sin((chars_drawn_so_far + idx) * 0.35 + payload.step_id) * 0.9 * wobble_scale
                wobble_y = ch_y + baseline_wave + rng.uniform(-0.7, 0.7) * wobble_scale
                ch_font = elem.char_fonts[idx] if idx < len(elem.char_fonts) else fallback_font
                draw_overlay.text((ch_x, wobble_y), ch, fill=elem.color, font=ch_font)

                if payload.step_id == active_step_id and idx == len(chars_to_render) - 1:
                    pen_tip_pos = (ch_x + ch_w, ch_y + elem.font_size * 0.75)
                    pen_tip_color = elem.color

            chars_drawn_so_far += take

    # Composite alpha overlay over base canvas
    result = Image.alpha_composite(canvas, overlay)

    # 3. Draw active pen tip indicator if pen is currently writing
    if show_pen_tip and pen_tip_pos and 0.0 < step_progress < 1.0:
        draw_result = ImageDraw.Draw(result)
        draw_pen_tip_indicator(draw_result, pen_tip_pos[0], pen_tip_pos[1], pen_color=pen_tip_color)

    return result.convert("RGB")
