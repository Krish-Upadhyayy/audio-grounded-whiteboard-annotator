"""Unit tests for media loader and metadata inspector."""

from pathlib import Path
import struct
import tempfile
import unittest
import wave

import numpy as np
from PIL import Image

from src.media_loader import inspect_audio, inspect_image


class TestMediaLoader(unittest.TestCase):
    """Test suite for image and audio inspection."""

    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.temp_path = Path(self.temp_dir.name)

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def test_inspect_image_with_content_box(self) -> None:
        # Create a 400x300 white canvas with a black rectangle in the center (100,50) to (250,150)
        img = Image.new("RGB", (400, 300), color=(255, 255, 255))
        arr = np.array(img)
        # Put black content
        arr[50:150, 100:250] = [0, 0, 0]
        test_img = Image.fromarray(arr)

        img_path = self.temp_path / "diagram.png"
        test_img.save(img_path)

        meta = inspect_image(img_path)
        self.assertEqual(meta.width, 400)
        self.assertEqual(meta.height, 300)
        self.assertAlmostEqual(meta.aspect_ratio, round(400 / 300, 4))
        self.assertIsNotNone(meta.content_bbox)

        bbox = meta.content_bbox
        self.assertIsNotNone(bbox)
        # Check coordinates match our inserted rectangle
        self.assertEqual(bbox.x_min, 100)
        self.assertEqual(bbox.x_max, 249)
        self.assertEqual(bbox.y_min, 50)
        self.assertEqual(bbox.y_max, 149)
        self.assertEqual(bbox.content_width, 150)
        self.assertEqual(bbox.content_height, 100)
        self.assertGreater(bbox.whitespace_ratio, 0.8)

    def test_inspect_audio_wav(self) -> None:
        # Generate a standard 1-second mono 16kHz WAV file using standard wave library
        wav_path = self.temp_path / "sample.wav"
        sample_rate = 16000
        duration_seconds = 1.0
        n_frames = int(sample_rate * duration_seconds)

        with wave.open(str(wav_path), "wb") as wf:
            wf.setnchannels(1)  # Mono
            wf.setsampwidth(2)  # 16-bit
            wf.setframerate(sample_rate)
            # Write silent/dummy frames
            wf.writeframes(struct.pack(f"<{n_frames}h", *([0] * n_frames)))

        meta = inspect_audio(wav_path)
        self.assertEqual(meta.format, "wav")
        self.assertEqual(meta.sample_rate, 16000)
        self.assertEqual(meta.channels, 1)
        self.assertAlmostEqual(meta.duration_seconds, 1.0, places=1)
        self.assertGreater(meta.file_size_bytes, 0)


if __name__ == "__main__":
    unittest.main()
