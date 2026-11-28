"""Integration tests for end-to-end video rendering and pipeline CLI."""

from pathlib import Path
import struct
import tempfile
import unittest
import wave

from PIL import Image

from app import create_gradio_app
from src.pipeline import run_pipeline
from src.schemas import AnnotationPlan, AnnotationStep, StrokeStyle
from src.video_renderer import render_annotated_video


class TestPipelineAndRenderer(unittest.TestCase):
    """End-to-end integration tests for video rendering and CLI pipeline."""

    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.temp_path = Path(self.temp_dir.name)

        # Create tiny 400x200 canvas
        self.img_path = self.temp_path / "test_q.png"
        img = Image.new("RGB", (400, 200), (255, 255, 255))
        img.save(self.img_path)

        # Create 1.0-second 16kHz mono WAV file
        self.aud_path = self.temp_path / "test_a.wav"
        sample_rate = 16000
        duration = 1.0
        n_frames = int(sample_rate * duration)
        with wave.open(str(self.aud_path), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sample_rate)
            wf.writeframes(struct.pack(f"<{n_frames}h", *([0] * n_frames)))

        self.plan = AnnotationPlan(
            question_summary="Kinematics numerical",
            problem_type="Kinematics",
            steps=[
                AnnotationStep(
                    step_id=1,
                    start_sec=0.0,
                    end_sec=0.8,
                    spoken_summary="Write equation",
                    intent="equation",
                    text_or_equation="v = 20 m/s",
                    norm_box=[100, 400, 600, 550],
                    stroke_style=StrokeStyle(color="#1E88E5", stroke_width=3.0, handwriting_jitter=0.1),
                )
            ],
        )

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def test_render_annotated_video_creates_valid_mp4(self) -> None:
        out_mp4 = self.temp_path / "output.mp4"
        result = render_annotated_video(
            image_path=self.img_path,
            audio_path=self.aud_path,
            plan=self.plan,
            output_path=out_mp4,
            fps=30,
        )

        self.assertTrue(out_mp4.is_file())
        self.assertGreater(result.file_size_bytes, 1000)
        self.assertEqual(result.total_frames, 30)
        self.assertAlmostEqual(result.duration_seconds, 1.0, places=1)
        self.assertEqual(result.width, 400)
        self.assertEqual(result.height, 200)

    def test_run_pipeline_with_custom_plan(self) -> None:
        out_mp4 = self.temp_path / "pipeline_result.mp4"
        plan_file = self.temp_path / "custom_plan.json"
        plan_file.write_text(self.plan.model_dump_json(indent=2))

        result = run_pipeline(
            image_path=self.img_path,
            audio_path=self.aud_path,
            output_video_path=out_mp4,
            plan_path=plan_file,
            fps=30,
        )

        self.assertTrue(out_mp4.is_file())
        self.assertEqual(result.output_path, out_mp4.resolve())

    def test_gradio_app_initialization(self) -> None:
        demo = create_gradio_app()
        self.assertIsNotNone(demo)


if __name__ == "__main__":
    unittest.main()
