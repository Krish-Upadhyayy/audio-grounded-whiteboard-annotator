"""Layout Grounder Module for the Automated Annotation System.

Maps normalized 0–1000 coordinates and semantic region hints from the Gemini
AnnotationPlan into concrete pixel-space bounding boxes on the target question image.
Detects printed content margins and stacks multi-step equations without colliding with
the printed question text or previous handwriting.
"""

from dataclasses import dataclass
from typing import List, Optional, Tuple

from src.media_loader import ContentBoundingBox
from src.schemas import AnnotationStep


@dataclass(frozen=True)
class PixelBox:
    """Represents a 2D bounding box in concrete pixel coordinates."""

    x: int
    y: int
    w: int
    h: int

    @property
    def x_min(self) -> int:
        return self.x

    @property
    def y_min(self) -> int:
        return self.y

    @property
    def x_max(self) -> int:
        return self.x + self.w

    @property
    def y_max(self) -> int:
        return self.y + self.h

    @property
    def center_x(self) -> float:
        return self.x + (self.w / 2.0)

    @property
    def center_y(self) -> float:
        return self.y + (self.h / 2.0)

    def intersects(self, other: "PixelBox", padding: int = 0) -> bool:
        """Check if this box intersects another box with optional padding."""
        return not (
            self.x_max + padding < other.x_min
            or self.x_min - padding > other.x_max
            or self.y_max + padding < other.y_min
            or self.y_min - padding > other.y_max
        )

    def clamped_to(self, max_width: int, max_height: int, margin: int = 15) -> "PixelBox":
        """Return a copy of the box clamped safely within image boundaries."""
        new_x = max(margin, min(self.x, max_width - margin - 20))
        new_y = max(margin, min(self.y, max_height - margin - 20))
        new_w = min(self.w, max_width - new_x - margin)
        new_h = min(self.h, max_height - new_y - margin)
        return PixelBox(x=new_x, y=new_y, w=max(20, new_w), h=max(15, new_h))


@dataclass(frozen=True)
class GroundedStep:
    """An AnnotationStep paired with its resolved, non-colliding pixel bounding box."""

    step: AnnotationStep
    pixel_box: PixelBox
    region_type: str


def norm_to_pixel_box(
    norm_box: List[float],
    img_width: int,
    img_height: int,
    min_w: int = 30,
    min_h: int = 20,
) -> PixelBox:
    """Convert a normalized [x_min, y_min, x_max, y_max] box (0-1000) to PixelBox."""
    x1 = int(round((norm_box[0] / 1000.0) * img_width))
    y1 = int(round((norm_box[1] / 1000.0) * img_height))
    x2 = int(round((norm_box[2] / 1000.0) * img_width))
    y2 = int(round((norm_box[3] / 1000.0) * img_height))

    w = max(min_w, x2 - x1)
    h = max(min_h, y2 - y1)

    return PixelBox(x=x1, y=y1, w=w, h=h).clamped_to(img_width, img_height)


class LayoutGrounder:
    """Computes collision-free pixel coordinates for explanation steps on question images."""

    def __init__(
        self,
        img_width: int,
        img_height: int,
        content_bbox: Optional[ContentBoundingBox] = None,
        line_spacing_px: int = 24,
        margin_px: int = 25,
    ):
        self.img_width = img_width
        self.img_height = img_height
        self.content_bbox = content_bbox
        self.line_spacing = max(line_spacing_px, int(round(img_height * 0.022)))
        self.min_step_height = max(64, int(round(img_height * 0.068)))
        # Generous outer safe margin (at least 3% of width, e.g. ~80px at 2668px, ~38px at 1280px)
        self.margin = max(margin_px, int(round(img_width * 0.03)))
        self.safe_min_x = self.margin
        self.safe_max_x = img_width - self.margin
        self.safe_min_y = self.margin
        self.safe_max_y = img_height - self.margin

        # Keep right workspace clear of top-right logos/headers and question underline (~18% from top)
        top_logo_clearance = int(round(img_height * 0.18))

        # Determine workspace boundaries based on detected question content
        if content_bbox and content_bbox.content_height > 0:
            # Bottom workspace begins below the detected question box
            self.bottom_workspace_y_start = min(
                img_height - max(120, self.min_step_height * 2),
                content_bbox.y_max + self.line_spacing,
            )
            self.right_workspace_x_start = min(
                img_width - 200,
                content_bbox.x_max + self.line_spacing,
            )
            self.right_col_y_start = max(self.margin, top_logo_clearance, content_bbox.y_min)
        else:
            # Fallback if image was entirely blank or no bbox available
            self.bottom_workspace_y_start = int(img_height * 0.40)
            self.right_workspace_x_start = int(img_width * 0.55)
            self.right_col_y_start = max(self.margin, top_logo_clearance)

        # Safe center-right column in open whitespace (clear of left options A-D and right margin)
        if (self.safe_max_x - self.right_workspace_x_start) >= 320:
            self.right_col_x = self.right_workspace_x_start
        else:
            self.right_col_x = int(img_width * 0.44)

    def ground_steps(self, steps: List[AnnotationStep]) -> List[GroundedStep]:
        """Ground an ordered list of AnnotationSteps into non-colliding pixel boxes.

        Underlines/highlights keep their targeted text coordinates.
        Equations, notes, and workspace annotations are stacked cleanly down the workspace
        without overlapping previously placed equations or the question header.
        """
        grounded_steps: List[GroundedStep] = []
        workspace_placed_boxes: List[PixelBox] = []
        underline_boxes: List[PixelBox] = []

        # Running vertical cursors for bottom and right workspace stacking
        current_bottom_y = self.bottom_workspace_y_start
        current_right_y = self.right_col_y_start

        for step in steps:
            raw_box = norm_to_pixel_box(step.norm_box, self.img_width, self.img_height)

            if step.intent in ("underline", "highlight", "checkmark"):
                # Underlines, highlights, and checkmarks target specific text/options directly.
                # Keep underlines tight to the targeted expression (never spanning full slide width).
                if step.intent == "underline":
                    short_target = len((step.text_or_equation or "").strip()) <= 18
                    max_underline_w = int(self.img_width * (0.24 if short_target else 0.36))
                    if raw_box.w > max_underline_w:
                        # Keep the right/target portion where coordinates/values typically sit
                        shift_x = raw_box.x + (raw_box.w - max_underline_w) if short_target else raw_box.x
                        resolved_box = PixelBox(
                            x=shift_x,
                            y=raw_box.y,
                            w=max_underline_w,
                            h=raw_box.h,
                        ).clamped_to(self.img_width, self.img_height, margin=max(20, self.margin // 2))
                    else:
                        resolved_box = raw_box.clamped_to(
                            self.img_width, self.img_height, margin=max(20, self.margin // 2)
                        )
                    underline_boxes.append(resolved_box)
                    # Push right workspace start below any question underline + breathing room
                    min_clear_y = resolved_box.y_max + max(36, int(round(self.img_height * 0.03)))
                    if current_right_y < min_clear_y and resolved_box.y_max < int(self.img_height * 0.35):
                        current_right_y = min_clear_y
                else:
                    resolved_box = raw_box.clamped_to(
                        self.img_width, self.img_height, margin=max(20, self.margin // 2)
                    )
                    if step.intent == "highlight":
                        underline_boxes.append(resolved_box)
                region_type = step.region_hint

            elif step.intent == "arrow":
                resolved_box = raw_box.clamped_to(
                    self.img_width, self.img_height, margin=self.margin
                )
                region_type = step.region_hint

            elif step.intent == "box" and grounded_steps:
                # Box intent always wraps the most recent equation/note result tightly
                # and stays strictly inside safe_max_x/safe_max_y (including 5px overshoot).
                target_step = next(
                    (g for g in reversed(grounded_steps) if g.step.intent in ("equation", "note")),
                    grounded_steps[-1],
                )
                prev_box = target_step.pixel_box
                pad = max(12, int(round(self.img_height * 0.012)))
                box_margin = self.margin + 8
                resolved_box = PixelBox(
                    x=prev_box.x - pad,
                    y=prev_box.y - pad,
                    w=prev_box.w + (2 * pad),
                    h=prev_box.h + (2 * pad),
                ).clamped_to(self.img_width, self.img_height, margin=box_margin)
                region_type = "box_target"

            elif step.region_hint == "right_workspace":
                # Stack sequentially at current_right_y (no skipped vertical gaps) inside safe bounds
                target_x = max(self.right_col_x, min(raw_box.x, self.right_col_x + 40))
                target_y = max(current_right_y, self.right_col_y_start)
                max_line_h = max(self.min_step_height + 24, int(round(self.img_height * 0.095)))
                step_height = min(max(self.min_step_height, raw_box.h), max_line_h)
                max_col_w = max(240, self.safe_max_x - target_x)
                step_width = max(240, min(max_col_w, max(raw_box.w, int(max_col_w * 0.85))))

                candidate_box = PixelBox(
                    x=target_x,
                    y=target_y,
                    w=step_width,
                    h=step_height,
                ).clamped_to(self.img_width, self.img_height, margin=self.margin)

                while any(
                    candidate_box.intersects(b, padding=8)
                    for b in (workspace_placed_boxes + underline_boxes)
                ):
                    target_y += self.line_spacing
                    candidate_box = PixelBox(
                        x=target_x,
                        y=target_y,
                        w=step_width,
                        h=step_height,
                    ).clamped_to(self.img_width, self.img_height, margin=self.margin)
                    if target_y + step_height >= self.img_height - self.margin:
                        break

                resolved_box = candidate_box
                workspace_placed_boxes.append(resolved_box)
                current_right_y = resolved_box.y_max + self.line_spacing
                region_type = "right_workspace"

            else:
                # Bottom workspace stacking (sequentially at current_bottom_y without vertical gaps)
                target_x = max(self.margin, raw_box.x)
                target_y = current_bottom_y
                max_line_h = max(self.min_step_height + 24, int(round(self.img_height * 0.095)))
                step_height = min(max(self.min_step_height, raw_box.h), max_line_h)
                step_width = max(240, min(raw_box.w, self.safe_max_x - target_x))

                # If bottom workspace is full, overflow cleanly into the right workspace column
                if (
                    target_y + step_height > self.safe_max_y
                    and (self.safe_max_x - self.right_col_x) >= 260
                    and current_right_y + step_height <= self.safe_max_y
                ):
                    target_x = self.right_col_x
                    target_y = current_right_y
                    step_width = max(240, self.safe_max_x - target_x)
                    used_right_overflow = True
                else:
                    used_right_overflow = False

                candidate_box = PixelBox(
                    x=target_x,
                    y=target_y,
                    w=step_width,
                    h=step_height,
                ).clamped_to(self.img_width, self.img_height, margin=self.margin)

                # Collision check against existing placed steps
                while any(
                    candidate_box.intersects(b, padding=8)
                    for b in (workspace_placed_boxes + underline_boxes)
                ):
                    target_y += self.line_spacing // 2
                    candidate_box = PixelBox(
                        x=target_x,
                        y=target_y,
                        w=step_width,
                        h=step_height,
                    ).clamped_to(self.img_width, self.img_height, margin=self.margin)
                    if target_y + step_height >= self.img_height - self.margin:
                        break

                resolved_box = candidate_box
                workspace_placed_boxes.append(resolved_box)
                if used_right_overflow:
                    current_right_y = resolved_box.y_max + self.line_spacing
                    region_type = "right_workspace"
                else:
                    current_bottom_y = resolved_box.y_max + self.line_spacing
                    region_type = "bottom_workspace"

            grounded_steps.append(
                GroundedStep(
                    step=step,
                    pixel_box=resolved_box,
                    region_type=region_type,
                )
            )

        return grounded_steps
