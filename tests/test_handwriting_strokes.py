"""Unit tests for handwriting stroke generation and progressive rendering."""

import unittest
from PIL import Image

from src.handwriting_strokes import (
    HandwrittenTextElement,
    StrokePath,
    generate_arrow_strokes,
    generate_box_strokes,
    generate_checkmark_strokes,
    generate_handwriting_payload,
    generate_highlight_strokes,
    generate_organic_line_points,
    generate_underline_strokes,
    hex_to_rgba,
    normalize_math_text,
    render_strokes_at_progress,
    resolve_glyph,
)
from src.layout_grounder import GroundedStep, PixelBox
from src.schemas import AnnotationStep, StrokeStyle


class TestHandwritingStrokes(unittest.TestCase):
    """Test suite for stroke math, jitter, and progressive rendering."""

    def test_hex_to_rgba(self) -> None:
        self.assertEqual(hex_to_rgba("#E53935", 255), (229, 57, 53, 255))
        self.assertEqual(hex_to_rgba("1E88E5", 128), (30, 136, 229, 128))
        self.assertEqual(hex_to_rgba("FFF", 200), (255, 255, 255, 200))

    def test_organic_line_points_jitter(self) -> None:
        pts = generate_organic_line_points(10.0, 50.0, 200.0, 50.0, jitter_strength=0.3, num_points=25)
        self.assertGreaterEqual(len(pts), 10)
        self.assertEqual(pts[0], (10.0, 50.0))

        # Check that line is not strictly a flat line (y varies due to micro-jitter)
        y_values = [p[1] for p in pts]
        self.assertTrue(any(y != 50.0 for y in y_values))

    def test_stroke_generators(self) -> None:
        box = PixelBox(x=100, y=200, w=300, h=60)
        color = (30, 136, 229, 255)

        # Underline
        underlines = generate_underline_strokes(box, color)
        self.assertEqual(len(underlines), 1)
        self.assertGreater(underlines[0].total_length, 250.0)

        # Highlight
        highlights = generate_highlight_strokes(box, color)
        self.assertEqual(len(highlights), 1)
        self.assertTrue(highlights[0].is_highlight)

        # Arrow
        arrows = generate_arrow_strokes(box, color)
        self.assertEqual(len(arrows), 3)  # Shaft + 2 wings

        # Box
        boxes = generate_box_strokes(box, color)
        self.assertEqual(len(boxes), 4)  # 4 edges

        # Checkmark
        checks = generate_checkmark_strokes(box, color)
        self.assertEqual(len(checks), 2)  # Hook + upswing

    def test_progressive_rendering_at_milestones(self) -> None:
        canvas = Image.new("RGB", (600, 300), (255, 255, 255))
        box = PixelBox(x=50, y=50, w=200, h=40)

        step = AnnotationStep(
            step_id=1,
            start_sec=0.0,
            end_sec=2.0,
            spoken_summary="Write formula",
            intent="equation",
            text_or_equation="v = u + at",
            norm_box=[100, 100, 400, 200],
        )
        grounded = GroundedStep(step=step, pixel_box=box, region_type="bottom_workspace")
        payload = generate_handwriting_payload(grounded)

        # 1. Progress = 0.0 (clean canvas)
        img_0 = render_strokes_at_progress(canvas, [payload], active_step_id=1, step_progress=0.0)
        self.assertEqual(img_0.size, (600, 300))

        # 2. Progress = 0.5 (half revealed + pen tip)
        img_50 = render_strokes_at_progress(canvas, [payload], active_step_id=1, step_progress=0.5, show_pen_tip=True)
        self.assertEqual(img_50.size, (600, 300))

        # 3. Progress = 1.0 (fully revealed)
        img_100 = render_strokes_at_progress(canvas, [payload], active_step_id=1, step_progress=1.0)
        self.assertEqual(img_100.size, (600, 300))

        # Pixel data should change as progress advances
        self.assertNotEqual(img_0.tobytes(), img_50.tobytes())
        self.assertNotEqual(img_50.tobytes(), img_100.tobytes())

    def test_normalize_math_text(self) -> None:
        raw = r"$d = \sqrt{(x_2 - x_1)^2 + (y_2 - y_1)^2}$"
        self.assertEqual(normalize_math_text(raw), "d = √((x₂ - x₁)² + (y₂ - y₁)²)")
        self.assertEqual(normalize_math_text(r"\sqrt{25} = 5 \times 1"), "√25 = 5 × 1")
        self.assertEqual(normalize_math_text(r"\frac{a}{b} + c^3"), "a/b + c³")
        raw_3d = r"\sqrt{(x_2 - x_1)^2 + (y_2 - y_1)^2 + (z_2 - z_1)^2}"
        self.assertEqual(normalize_math_text(raw_3d), "√((x₂ - x₁)² + (y₂ - y₁)² + (z₂ - z₁)²)")

    def test_subscript_glyph_safety_and_wrapping(self) -> None:
        disp_ch, sub_size, y_off, _ = resolve_glyph("₂", base_size=40)
        self.assertEqual(disp_ch, "2")
        self.assertLess(sub_size, 40)
        self.assertGreater(y_off, 0.0)

        # Narrow box must wrap long equation instead of overflowing box.x_max
        narrow_box = PixelBox(x=100, y=100, w=300, h=140)
        step = AnnotationStep(
            step_id=1,
            start_sec=0.0,
            end_sec=2.0,
            spoken_summary="Distance formula",
            intent="equation",
            text_or_equation="d = √((x₂ - x₁)² + (y₂ - y₁)²)",
            norm_box=[100, 100, 400, 300],
        )
        grounded = GroundedStep(step=step, pixel_box=narrow_box, region_type="right_workspace")
        payload = generate_handwriting_payload(grounded, img_height=1080)
        self.assertGreaterEqual(len(payload.text_elements), 2)
        for elem in payload.text_elements:
            self.assertLessEqual(elem.x + elem.rendered_width, narrow_box.x_max + 4)


if __name__ == "__main__":
    unittest.main()
