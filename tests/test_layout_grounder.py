"""Unit tests for Layout Grounder and workspace collision avoidance."""

import unittest

from src.layout_grounder import LayoutGrounder, PixelBox, norm_to_pixel_box
from src.media_loader import ContentBoundingBox
from src.schemas import AnnotationStep, StrokeStyle


class TestLayoutGrounder(unittest.TestCase):
    """Test suite for coordinate translation and collision-free grounding."""

    def test_norm_to_pixel_box(self) -> None:
        norm_box = [100.0, 200.0, 500.0, 400.0]
        p_box = norm_to_pixel_box(norm_box, img_width=1000, img_height=500)

        self.assertEqual(p_box.x, 100)
        self.assertEqual(p_box.y, 100)
        self.assertEqual(p_box.w, 400)
        self.assertEqual(p_box.h, 100)
        self.assertEqual(p_box.x_max, 500)
        self.assertEqual(p_box.y_max, 200)

    def test_pixel_box_clamped_to(self) -> None:
        out_of_bounds = PixelBox(x=-50, y=1050, w=500, h=500)
        clamped = out_of_bounds.clamped_to(max_width=1000, max_height=800, margin=20)

        self.assertGreaterEqual(clamped.x, 20)
        self.assertLessEqual(clamped.x_max, 980)
        self.assertLessEqual(clamped.y_max, 780)

    def test_pixel_box_intersection(self) -> None:
        b1 = PixelBox(x=10, y=10, w=100, h=50)
        b2 = PixelBox(x=50, y=30, w=100, h=50)  # Overlaps b1
        b3 = PixelBox(x=200, y=200, w=50, h=50)  # Disjoint

        self.assertTrue(b1.intersects(b2))
        self.assertTrue(b2.intersects(b1))
        self.assertFalse(b1.intersects(b3))

    def test_workspace_equation_stacking_without_collisions(self) -> None:
        # Detected question content in top 250px
        content_bbox = ContentBoundingBox(
            x_min=50,
            y_min=50,
            x_max=950,
            y_max=250,
            content_width=900,
            content_height=200,
            whitespace_ratio=0.75,
        )

        grounder = LayoutGrounder(img_width=1280, img_height=720, content_bbox=content_bbox)

        # Three consecutive equations targeted in bottom workspace
        steps = [
            AnnotationStep(
                step_id=1,
                start_sec=0.0,
                end_sec=1.0,
                spoken_summary="Step 1",
                intent="equation",
                text_or_equation="v = u + at",
                region_hint="bottom_workspace",
                norm_box=[100, 400, 500, 480],
            ),
            AnnotationStep(
                step_id=2,
                start_sec=1.0,
                end_sec=2.0,
                spoken_summary="Step 2",
                intent="equation",
                text_or_equation="v = 0 + (2.5)(8)",
                region_hint="bottom_workspace",
                norm_box=[100, 410, 500, 490],  # Overlaps step 1 in norm coords
            ),
            AnnotationStep(
                step_id=3,
                start_sec=2.0,
                end_sec=3.0,
                spoken_summary="Step 3",
                intent="equation",
                text_or_equation="s = ut + 0.5at^2",
                region_hint="bottom_workspace",
                norm_box=[100, 420, 500, 500],  # Overlaps step 1 & 2 in norm coords
            ),
        ]

        grounded = grounder.ground_steps(steps)
        self.assertEqual(len(grounded), 3)

        # Equations must start below question content
        self.assertGreaterEqual(grounded[0].pixel_box.y_min, content_bbox.y_max)

        # Verify vertical monotonic stacking: step 2 is below step 1, step 3 is below step 2
        box1 = grounded[0].pixel_box
        box2 = grounded[1].pixel_box
        box3 = grounded[2].pixel_box

        self.assertGreater(box2.y_min, box1.y_min)
        self.assertGreater(box3.y_min, box2.y_min)

        # Verify no intersections between stacked equations
        self.assertFalse(box1.intersects(box2))
        self.assertFalse(box2.intersects(box3))

    def test_large_stray_box_wraps_previous_equation(self) -> None:
        content_bbox = ContentBoundingBox(
            x_min=50,
            y_min=50,
            x_max=1100,
            y_max=800,
            content_width=1050,
            content_height=750,
            whitespace_ratio=0.6,
        )
        grounder = LayoutGrounder(img_width=1600, img_height=1000, content_bbox=content_bbox)
        steps = [
            AnnotationStep(
                step_id=1,
                start_sec=0.0,
                end_sec=2.0,
                spoken_summary="Write distance formula",
                intent="equation",
                text_or_equation="d = sqrt((4-1)^2 + (6-2)^2) = 5",
                region_hint="right_workspace",
                norm_box=[550, 200, 950, 280],
            ),
            AnnotationStep(
                step_id=2,
                start_sec=2.0,
                end_sec=3.0,
                spoken_summary="Box final answer",
                intent="box",
                text_or_equation="d = 5",
                region_hint="bottom_workspace",
                # Giant stray norm_box that would otherwise cross the middle/options
                norm_box=[80, 400, 800, 750],
            ),
        ]
        grounded = grounder.ground_steps(steps)
        eq_box = grounded[0].pixel_box
        box_step = grounded[1].pixel_box

        # Giant stray box must be clamped to wrap the equation tightly instead of [80, 400, 800, 750]
        self.assertLessEqual(box_step.w, eq_box.w + 30)
        self.assertLessEqual(box_step.h, eq_box.h + 30)

    def test_underline_and_first_equation_no_overlap(self) -> None:
        content_bbox = ContentBoundingBox(
            x_min=60,
            y_min=140,
            x_max=1850,
            y_max=720,
            content_width=1790,
            content_height=580,
            whitespace_ratio=0.75,
        )
        grounder = LayoutGrounder(img_width=2668, img_height=1500, content_bbox=content_bbox)
        steps = [
            AnnotationStep(
                step_id=1,
                start_sec=4.0,
                end_sec=4.7,
                spoken_summary="Underline A(1, 2)",
                intent="underline",
                text_or_equation="A(1, 2)",
                region_hint="question_equation",
                norm_box=[490, 95, 575, 145],
            ),
            AnnotationStep(
                step_id=2,
                start_sec=13.0,
                end_sec=20.0,
                spoken_summary="Write distance formula",
                intent="equation",
                text_or_equation="d = √((x₂ - x₁)² + (y₂ - y₁)²)",
                region_hint="right_workspace",
                norm_box=[600, 110, 950, 200],
            ),
        ]
        grounded = grounder.ground_steps(steps)
        ul_box = grounded[0].pixel_box
        eq_box = grounded[1].pixel_box
        self.assertFalse(ul_box.intersects(eq_box, padding=10))
        self.assertGreaterEqual(eq_box.y_min, ul_box.y_max + 30)


if __name__ == "__main__":
    unittest.main()
