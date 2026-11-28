"""Unit tests for input validation module."""

from pathlib import Path
import tempfile
import unittest

from PIL import Image

from src.validators import (
    CorruptMediaError,
    EmptyFileError,
    MediaFileNotFoundError,
    UnsupportedFormatError,
    validate_audio_file,
    validate_image_file,
    validate_inputs,
    validate_question_text,
)


class TestValidators(unittest.TestCase):
    """Test suite for file and input validators."""

    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.temp_path = Path(self.temp_dir.name)

        # Create a valid test image
        self.valid_img_path = self.temp_path / "test_question.png"
        img = Image.new("RGB", (200, 100), color=(255, 255, 255))
        img.save(self.valid_img_path)

        # Create a valid test audio (dummy content for extension/existence check)
        self.valid_aud_path = self.temp_path / "test_narration.wav"
        self.valid_aud_path.write_bytes(b"RIFFdummydataWAVEfmt ")

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def test_validate_image_file_success(self) -> None:
        result = validate_image_file(self.valid_img_path)
        self.assertEqual(result, self.valid_img_path.resolve())

    def test_validate_image_file_not_found(self) -> None:
        missing = self.temp_path / "does_not_exist.png"
        with self.assertRaises(MediaFileNotFoundError):
            validate_image_file(missing)

    def test_validate_image_file_empty(self) -> None:
        empty = self.temp_path / "empty.png"
        empty.touch()
        with self.assertRaises(EmptyFileError):
            validate_image_file(empty)

    def test_validate_image_file_unsupported_ext(self) -> None:
        bad_ext = self.temp_path / "file.exe"
        bad_ext.write_text("dummy")
        with self.assertRaises(UnsupportedFormatError):
            validate_image_file(bad_ext)

    def test_validate_image_file_corrupt(self) -> None:
        corrupt = self.temp_path / "corrupt.png"
        corrupt.write_bytes(b"not a valid png header at all")
        with self.assertRaises(CorruptMediaError):
            validate_image_file(corrupt)

    def test_validate_audio_file_success(self) -> None:
        result = validate_audio_file(self.valid_aud_path)
        self.assertEqual(result, self.valid_aud_path.resolve())

    def test_validate_audio_file_not_found(self) -> None:
        missing = self.temp_path / "does_not_exist.wav"
        with self.assertRaises(MediaFileNotFoundError):
            validate_audio_file(missing)

    def test_validate_audio_file_empty(self) -> None:
        empty = self.temp_path / "empty.wav"
        empty.touch()
        with self.assertRaises(EmptyFileError):
            validate_audio_file(empty)

    def test_validate_audio_file_unsupported_ext(self) -> None:
        bad_ext = self.temp_path / "narration.txt"
        bad_ext.write_text("hello")
        with self.assertRaises(UnsupportedFormatError):
            validate_audio_file(bad_ext)

    def test_validate_question_text(self) -> None:
        self.assertIsNone(validate_question_text(None))
        self.assertIsNone(validate_question_text("   "))
        self.assertEqual(
            validate_question_text("  Calculate kinetic energy.  "),
            "Calculate kinetic energy.",
        )

    def test_validate_inputs_composite(self) -> None:
        img, aud, text = validate_inputs(
            self.valid_img_path,
            self.valid_aud_path,
            " Find acceleration ",
        )
        self.assertEqual(img, self.valid_img_path.resolve())
        self.assertEqual(aud, self.valid_aud_path.resolve())
        self.assertEqual(text, "Find acceleration")


if __name__ == "__main__":
    unittest.main()
