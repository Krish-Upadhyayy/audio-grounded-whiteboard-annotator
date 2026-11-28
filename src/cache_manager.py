"""Disk-based API response caching module for the Automated Annotation System.

Generates deterministic SHA-256 cache keys based on raw image bytes, audio bytes,
prompt/version string, and model identifier. Caches structured JSON responses on disk
so subsequent runs with identical inputs never make redundant LLM API calls, preserving
free-tier quotas and accelerating local iterations.
"""

from datetime import datetime, timezone
import hashlib
import json
import logging
from pathlib import Path
import tempfile
from typing import Any, Dict, Optional, Union

from src.config import config

logger = logging.getLogger(__name__)


def generate_cache_key(
    image_bytes: bytes,
    audio_bytes: bytes,
    prompt_or_version: str,
    model_name: str,
    extra_params: Optional[Dict[str, Any]] = None,
) -> str:
    """Generate a deterministic SHA-256 hash digest from media bytes and request metadata.

    Args:
        image_bytes: Raw binary content of the input question image.
        audio_bytes: Raw binary content of the input audio narration.
        prompt_or_version: LLM prompt template string or prompt version tag.
        model_name: Name of the AI model (e.g. 'gemini-2.5-flash').
        extra_params: Optional dictionary of generation parameters (e.g., temperature).

    Returns:
        Hexadecimal SHA-256 string (64 characters).
    """
    hasher = hashlib.sha256()

    # Prepend byte lengths to prevent length-extension ambiguities
    hasher.update(len(image_bytes).to_bytes(8, byteorder="big"))
    hasher.update(image_bytes)

    hasher.update(len(audio_bytes).to_bytes(8, byteorder="big"))
    hasher.update(audio_bytes)

    hasher.update(prompt_or_version.strip().encode("utf-8"))
    hasher.update(model_name.strip().encode("utf-8"))

    if extra_params:
        serialized_params = json.dumps(extra_params, sort_keys=True).encode("utf-8")
        hasher.update(serialized_params)

    return hasher.hexdigest()


def generate_cache_key_from_files(
    image_path: Union[str, Path],
    audio_path: Union[str, Path],
    prompt_or_version: str,
    model_name: str,
    extra_params: Optional[Dict[str, Any]] = None,
) -> str:
    """Convenience helper to generate a cache key directly from file paths.

    Args:
        image_path: Path to the validated image file.
        audio_path: Path to the validated audio file.
        prompt_or_version: Prompt template or version string.
        model_name: Target model name.
        extra_params: Optional dict of generation config.

    Returns:
        Hexadecimal SHA-256 string.
    """
    img_bytes = Path(image_path).read_bytes()
    aud_bytes = Path(audio_path).read_bytes()

    return generate_cache_key(
        image_bytes=img_bytes,
        audio_bytes=aud_bytes,
        prompt_or_version=prompt_or_version,
        model_name=model_name,
        extra_params=extra_params,
    )


class CacheManager:
    """Manages disk-backed JSON cache storage and retrieval."""

    def __init__(self, cache_dir: Optional[Path] = None):
        """Initialize the CacheManager with a target directory.

        Args:
            cache_dir: Target directory path for cached files (defaults to config.cache_dir).
        """
        self.cache_dir = Path(cache_dir or config.cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def _get_cache_file_path(self, cache_key: str) -> Path:
        """Return the absolute path for a given cache key."""
        return self.cache_dir / f"{cache_key}.json"

    def has(self, cache_key: str) -> bool:
        """Check if a valid cache entry exists for the given key."""
        return self._get_cache_file_path(cache_key).is_file()

    def get(self, cache_key: str) -> Optional[Dict[str, Any]]:
        """Retrieve cached response data if available.

        Args:
            cache_key: 64-char hexadecimal cache key.

        Returns:
            The cached payload dictionary or None if absent/corrupted.
        """
        cache_file = self._get_cache_file_path(cache_key)
        if not cache_file.is_file():
            return None

        try:
            with open(cache_file, "r", encoding="utf-8") as f:
                envelope = json.load(f)
                return envelope.get("data")
        except (json.JSONDecodeError, OSError) as e:
            logger.warning("Failed to read cache file '%s': %s", cache_file, e)
            return None

    def get_envelope(self, cache_key: str) -> Optional[Dict[str, Any]]:
        """Retrieve full cache envelope including metadata and creation timestamp."""
        cache_file = self._get_cache_file_path(cache_key)
        if not cache_file.is_file():
            return None

        try:
            with open(cache_file, "r", encoding="utf-8") as f:
                return json.load(f)
        except (json.JSONDecodeError, OSError):
            return None

    def set(
        self,
        cache_key: str,
        data: Dict[str, Any],
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Path:
        """Atomically persist response data to disk under the specified cache key.

        Args:
            cache_key: 64-char hexadecimal cache key.
            data: Arbitrary JSON-serializable response dictionary (e.g. LLM parsed output).
            metadata: Optional dictionary with auxiliary info (model, elapsed_seconds, etc.).

        Returns:
            Path to the written cache file.
        """
        target_path = self._get_cache_file_path(cache_key)

        envelope = {
            "cache_key": cache_key,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "metadata": metadata or {},
            "data": data,
        }

        # Write to temporary file in the same directory, then rename atomically
        temp_file = tempfile.NamedTemporaryFile(
            mode="w",
            dir=self.cache_dir,
            delete=False,
            encoding="utf-8",
            suffix=".tmp",
        )
        try:
            with temp_file as f:
                json.dump(envelope, f, indent=2, ensure_ascii=False)
            Path(temp_file.name).replace(target_path)
            logger.info("Successfully cached entry: %s", target_path.name)
            return target_path
        except Exception:
            # Clean up temp file on failure
            temp_path = Path(temp_file.name)
            if temp_path.exists():
                temp_path.unlink()
            raise

    def delete(self, cache_key: str) -> bool:
        """Delete a single cached entry.

        Returns:
            True if removed, False if it did not exist.
        """
        cache_file = self._get_cache_file_path(cache_key)
        if cache_file.exists():
            cache_file.unlink()
            return True
        return False

    def clear(self) -> int:
        """Delete all cached JSON entries.

        Returns:
            Count of deleted files.
        """
        count = 0
        for cache_file in self.cache_dir.glob("*.json"):
            try:
                cache_file.unlink()
                count += 1
            except OSError:
                pass
        return count


# Global default cache manager instance
cache_manager = CacheManager()
