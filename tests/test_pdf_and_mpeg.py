"""Unit and integration tests for PDF question and MPEG audio support (Step 7)."""

from pathlib import Path
import struct
import tempfile
import unittest
import wave

from PIL import Image

from src.media_loader import (
    convert_pdf_to_cached_image,
    extract_audio_from_media,
    inspect_audio,
    inspect_image,
    load_question_image,
    render_pdf_page_to_image,
)
from src.pipeline import run_pipeline
from src.schemas import AnnotationPlan, AnnotationStep, StrokeStyle
from src.validators import (
    CorruptMediaError,
    EmptyFileError,
    validate_audio_file,
    validate_image_file,
    validate_inputs,
)
from src.video_renderer import get_ffmpeg_binary


class TestPdfAndMpegSupport(unittest.TestCase):
    """Test suite for PDF question documents and MPEG audio inputs."""

    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.temp_path = Path(self.temp_dir.name)

        # 1. Create a 2-page test PDF document using PIL
        self.pdf_path = self.temp_path / "test_question.pdf"
        img1 = Image.new("RGB", (600, 400), color=(255, 255, 255))
        img2 = Image.new("RGB", (600, 400), color=(240, 240, 240))
        img1.save(self.pdf_path, format="PDF", save_all=True, append_images=[img2])

        # 2. Create a valid test WAV file
        self.wav_path = self.temp_path / "test_audio.wav"
        sample_rate = 16000
        duration = 1.0
        n_frames = int(sample_rate * duration)
        with wave.open(str(self.wav_path), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sample_rate)
            wf.writeframes(struct.pack(f"<{n_frames}h", *([0] * n_frames)))

        # 3. Create an MPEG audio file from the WAV file using FFmpeg
        self.mpeg_path = self.temp_path / "test_narration.mpeg"
        ffmpeg_bin = get_ffmpeg_binary()
        import subprocess
        subprocess.run(
            [ffmpeg_bin, "-y", "-i", str(self.wav_path), "-c:a", "mp2", str(self.mpeg_path)],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=True,
        )

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def test_validate_pdf_success(self) -> None:
        valid = validate_image_file(self.pdf_path)
        self.assertEqual(valid, self.pdf_path.resolve())

    def test_validate_pdf_empty(self) -> None:
        empty_pdf = self.temp_path / "empty.pdf"
        empty_pdf.touch()
        with self.assertRaises(EmptyFileError):
            validate_image_file(empty_pdf)

    def test_validate_pdf_corrupt(self) -> None:
        corrupt_pdf = self.temp_path / "corrupt.pdf"
        corrupt_pdf.write_bytes(b"%PDF-1.4\ncorrupt content")
        with self.assertRaises(CorruptMediaError):
            validate_image_file(corrupt_pdf)

    def test_render_pdf_page_to_image(self) -> None:
        pil_img = render_pdf_page_to_image(self.pdf_path, page_index=0, dpi=150)
        self.assertIsInstance(pil_img, Image.Image)
        self.assertGreater(pil_img.width, 100)
        self.assertGreater(pil_img.height, 100)

    def test_render_pdf_page_out_of_range(self) -> None:
        with self.assertRaises(CorruptMediaError):
            render_pdf_page_to_image(self.pdf_path, page_index=99)

    def test_load_question_image_with_pdf(self) -> None:
        cached_path, pil_img = load_question_image(self.pdf_path, page_index=0, dpi=150)
        self.assertTrue(cached_path.is_file())
        self.assertEqual(cached_path.suffix.lower(), ".png")
        self.assertEqual(pil_img.size, (pil_img.width, pil_img.height))

    def test_inspect_image_with_pdf(self) -> None:
        meta = inspect_image(self.pdf_path, page_index=0)
        self.assertGreater(meta.width, 0)
        self.assertGreater(meta.height, 0)
        self.assertGreaterEqual(meta.content_bbox.whitespace_ratio, 0.0)

    def test_validate_mpeg_audio_success(self) -> None:
        valid = validate_audio_file(self.mpeg_path)
        self.assertEqual(valid, self.mpeg_path.resolve())

    def test_inspect_mpeg_audio(self) -> None:
        meta = inspect_audio(self.mpeg_path)
        self.assertAlmostEqual(meta.duration_seconds, 1.0, places=1)
        self.assertGreater(meta.sample_rate, 0)
        self.assertIn(meta.format, ["mpeg", "mp2", "mp3"])

    def test_extract_audio_from_media(self) -> None:
        extracted = extract_audio_from_media(self.mpeg_path)
        self.assertTrue(extracted.is_file())
        self.assertEqual(extracted.suffix.lower(), ".wav")
        meta = inspect_audio(extracted)
        self.assertEqual(meta.sample_rate, 16000)
        self.assertEqual(meta.channels, 1)

    def test_pipeline_with_pdf_and_mpeg(self) -> None:
        out_mp4 = self.temp_path / "pdf_pipeline_result.mp4"
        plan = AnnotationPlan(
            question_summary="Kinematics with PDF card",
            problem_type="Kinematics",
            steps=[
                AnnotationStep(
                    step_id=1,
                    start_sec=0.0,
                    end_sec=0.8,
                    spoken_summary="Note derivation",
                    intent="equation",
                    text_or_equation="v = u + at",
                    norm_box=[100, 300, 500, 450],
                    stroke_style=StrokeStyle(color="#1E88E5", stroke_width=3.0, handwriting_jitter=0.1),
                )
            ],
        )
        plan_file = self.temp_path / "plan.json"
        plan_file.write_text(plan.model_dump_json(indent=2))

        result = run_pipeline(
            image_path=self.pdf_path,
            audio_path=self.mpeg_path,
            output_video_path=out_mp4,
            plan_path=plan_file,
            pdf_page=1,
            fps=30,
        )

        self.assertTrue(out_mp4.is_file())
        self.assertEqual(result.output_path, out_mp4.resolve())
        self.assertAlmostEqual(result.duration_seconds, 1.0, places=1)


if __name__ == "__main__":
    unittest.main()
