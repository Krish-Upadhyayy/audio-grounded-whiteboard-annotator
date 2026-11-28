"""Unit tests for Step 2 schemas, planner, and timestamp sanitization."""

from pathlib import Path
import tempfile
import unittest
from unittest.mock import MagicMock, patch

from pydantic import ValidationError

from src.cache_manager import CacheManager
from src.gemini_planner import plan_annotations, sanitize_and_clamp_plan
from src.schemas import AnnotationPlan, AnnotationStep, StrokeStyle


class TestSchemasAndPlanner(unittest.TestCase):
    """Test suite for Step 2 data models and planner sanitization."""

    def test_stroke_style_defaults_and_hex_validation(self) -> None:
        # Default style
        style = StrokeStyle()
        self.assertEqual(style.color, "#1E88E5")
        self.assertEqual(style.stroke_width, 3.0)
        self.assertEqual(style.handwriting_jitter, 0.2)

        # Custom valid hex without hash prefix
        custom = StrokeStyle(color="E53935", stroke_width=4.5, handwriting_jitter=0.5)
        self.assertEqual(custom.color, "#E53935")

        # Invalid hex fallback
        bad_hex = StrokeStyle(color="not-a-color")
        self.assertEqual(bad_hex.color, "#1E88E5")

        # Jitter out of range
        with self.assertRaises(ValidationError):
            StrokeStyle(handwriting_jitter=1.5)

    def test_annotation_step_model_validation(self) -> None:
        step = AnnotationStep(
            step_id=1,
            start_sec=1.5,
            end_sec=3.2,
            spoken_summary="State the given values: u = 0, a = 2.5",
            intent="equation",
            text_or_equation="u = 0, a = 2.5 m/s^2",
            region_hint="bottom_workspace",
            norm_box=[100.0, 500.0, 400.0, 650.0],
        )
        self.assertEqual(step.step_id, 1)
        self.assertEqual(step.start_sec, 1.5)
        self.assertEqual(step.end_sec, 3.2)
        self.assertEqual(step.norm_box, [100.0, 500.0, 400.0, 650.0])

        # Test inverted box coordinates automatically fixed
        inverted_step = AnnotationStep(
            step_id=2,
            start_sec=3.2,
            end_sec=5.0,
            spoken_summary="Underline question",
            intent="underline",
            norm_box=[450.0, 600.0, 200.0, 500.0],  # x_min > x_max, y_min > y_max
        )
        self.assertEqual(inverted_step.norm_box, [200.0, 500.0, 450.0, 600.0])

    def test_annotation_plan_serialization(self) -> None:
        plan = AnnotationPlan(
            question_summary="Find velocity of accelerating car.",
            problem_type="Kinematics",
            steps=[
                AnnotationStep(
                    step_id=1,
                    start_sec=0.0,
                    end_sec=2.0,
                    spoken_summary="Apply v = u + at",
                    intent="equation",
                    text_or_equation="v = u + at",
                    norm_box=[100, 400, 500, 500],
                )
            ],
        )
        data = plan.model_dump()
        self.assertIn("question_summary", data)
        self.assertEqual(len(data["steps"]), 1)

        reconstructed = AnnotationPlan.model_validate(data)
        self.assertEqual(reconstructed.question_summary, plan.question_summary)
        self.assertEqual(reconstructed.steps[0].text_or_equation, "v = u + at")

    def test_sanitize_and_clamp_plan(self) -> None:
        # Create steps with:
        # - Out-of-order timestamps
        # - End time exceeding audio duration (audio_duration = 5.0)
        # - Negative start time
        # - Non-sequential step_id
        raw_plan = AnnotationPlan(
            question_summary="Car problem",
            steps=[
                AnnotationStep(
                    step_id=99,
                    start_sec=2.5,
                    end_sec=8.0,  # Exceeds audio duration (5.0)
                    spoken_summary="Step Two",
                    intent="box",
                    norm_box=[100, 200, 300, 400],
                ),
                AnnotationStep(
                    step_id=42,
                    start_sec=0.0,
                    end_sec=1.5,
                    spoken_summary="Step One",
                    intent="equation",
                    norm_box=[50, 50, 150, 150],
                ),
            ],
        )

        audio_duration = 5.0
        cleaned = sanitize_and_clamp_plan(raw_plan, audio_duration=audio_duration)

        # 1. Chronologically sorted
        self.assertEqual(cleaned.steps[0].spoken_summary, "Step One")
        self.assertEqual(cleaned.steps[1].spoken_summary, "Step Two")

        # 2. Sequential 1-indexed IDs
        self.assertEqual(cleaned.steps[0].step_id, 1)
        self.assertEqual(cleaned.steps[1].step_id, 2)

        # 3. Clamped end_sec within audio duration
        self.assertLessEqual(cleaned.steps[1].end_sec, audio_duration)
        self.assertGreater(cleaned.steps[1].end_sec, cleaned.steps[1].start_sec)

    def test_plan_annotations_with_cache_hit(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            temp_path = Path(tmp_dir)
            img_file = temp_path / "q.png"
            img_file.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 50)
            aud_file = temp_path / "a.wav"
            aud_file.write_bytes(b"RIFF" + b"\x00" * 36 + b"WAVEfmt " + b"\x00" * 50)

            # Pre-seed cache
            cm = CacheManager(cache_dir=temp_path / "cache")
            cached_plan_dict = {
                "question_summary": "Pre-cached solution",
                "problem_type": "Kinematics",
                "steps": [
                    {
                        "step_id": 1,
                        "start_sec": 0.0,
                        "end_sec": 2.0,
                        "spoken_summary": "Cached explanation",
                        "intent": "equation",
                        "text_or_equation": "x = vt",
                        "region_hint": "bottom_workspace",
                        "norm_box": [100.0, 400.0, 500.0, 600.0],
                        "stroke_style": {"color": "#1E88E5", "stroke_width": 3.0, "handwriting_jitter": 0.2},
                    }
                ],
            }

            with patch("src.gemini_planner.cache_manager", cm), patch(
                "src.gemini_planner.validate_inputs",
                return_value=(img_file, aud_file, None),
            ):
                # Compute expected key and store in cache
                from src.gemini_planner import PROMPT_VERSION, generate_cache_key
                key = generate_cache_key(
                    image_bytes=img_file.read_bytes(),
                    audio_bytes=aud_file.read_bytes(),
                    prompt_or_version=PROMPT_VERSION,
                    model_name="test-model",
                    extra_params={"question_text": "", "audio_duration": 4.0},
                )
                cm.set(key, cached_plan_dict)

                plan, is_cached = plan_annotations(
                    image_path=img_file,
                    audio_path=aud_file,
                    audio_duration=4.0,
                    model_name="test-model",
                )

                self.assertTrue(is_cached)
                self.assertEqual(plan.question_summary, "Pre-cached solution")
                self.assertEqual(plan.steps[0].text_or_equation, "x = vt")


if __name__ == "__main__":
    unittest.main()
