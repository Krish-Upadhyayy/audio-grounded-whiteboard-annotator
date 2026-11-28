"""Unit tests for cache manager module."""

from pathlib import Path
import tempfile
import unittest

from src.cache_manager import CacheManager, generate_cache_key


class TestCacheManager(unittest.TestCase):
    """Test suite for deterministic cache key generation and cache operations."""

    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.cache_dir = Path(self.temp_dir.name)
        self.manager = CacheManager(cache_dir=self.cache_dir)

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def test_deterministic_key_generation(self) -> None:
        img_bytes = b"fake-image-bytes-12345"
        aud_bytes = b"fake-audio-bytes-67890"
        prompt = "Extract numerical steps and generate bounding boxes"
        model = "gemini-2.5-flash"

        key1 = generate_cache_key(img_bytes, aud_bytes, prompt, model)
        key2 = generate_cache_key(img_bytes, aud_bytes, prompt, model)

        # Keys must be 64-char hex strings and identical for identical inputs
        self.assertEqual(len(key1), 64)
        self.assertEqual(key1, key2)

        # Changing image bytes must change the key
        key_diff_img = generate_cache_key(b"different-image", aud_bytes, prompt, model)
        self.assertNotEqual(key1, key_diff_img)

        # Changing audio bytes must change the key
        key_diff_aud = generate_cache_key(img_bytes, b"different-audio", prompt, model)
        self.assertNotEqual(key1, key_diff_aud)

        # Changing prompt must change the key
        key_diff_prompt = generate_cache_key(img_bytes, aud_bytes, "different prompt", model)
        self.assertNotEqual(key1, key_diff_prompt)

        # Changing model must change the key
        key_diff_model = generate_cache_key(img_bytes, aud_bytes, prompt, "gemini-1.5-pro")
        self.assertNotEqual(key1, key_diff_model)

    def test_cache_miss_returns_none(self) -> None:
        self.assertFalse(self.manager.has("nonexistentkey" * 4))
        self.assertIsNone(self.manager.get("nonexistentkey" * 4))

    def test_cache_save_and_retrieve(self) -> None:
        key = "a" * 64
        sample_data = {
            "steps": [
                {"step_index": 1, "text": "v = u + at", "start_time": 0.5, "end_time": 2.5}
            ]
        }
        metadata = {"model": "gemini-2.5-flash", "test": True}

        saved_path = self.manager.set(key, sample_data, metadata=metadata)
        self.assertTrue(saved_path.is_file())
        self.assertTrue(self.manager.has(key))

        retrieved = self.manager.get(key)
        self.assertEqual(retrieved, sample_data)

        envelope = self.manager.get_envelope(key)
        self.assertIsNotNone(envelope)
        self.assertEqual(envelope["cache_key"], key)
        self.assertEqual(envelope["metadata"]["model"], "gemini-2.5-flash")

    def test_cache_delete_and_clear(self) -> None:
        key1 = "1" * 64
        key2 = "2" * 64
        self.manager.set(key1, {"data": 1})
        self.manager.set(key2, {"data": 2})

        self.assertTrue(self.manager.has(key1))
        self.assertTrue(self.manager.delete(key1))
        self.assertFalse(self.manager.has(key1))

        # Clear remaining
        count = self.manager.clear()
        self.assertEqual(count, 1)
        self.assertFalse(self.manager.has(key2))


if __name__ == "__main__":
    unittest.main()
