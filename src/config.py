"""Centralized configuration module for the Automated Annotation System.

Handles environment variables, directory paths, and default processing parameters
safely with sensible fallbacks and type-safe access.
"""

from dataclasses import dataclass
import os
from pathlib import Path
from typing import FrozenSet, Optional
from dotenv import load_dotenv

# Automatically locate and load .env from the project root if present
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(_PROJECT_ROOT / ".env")


@dataclass(frozen=True)
class AppConfig:
    """Immutable application settings and default parameters."""

    # Paths
    project_root: Path = _PROJECT_ROOT
    cache_dir: Path = _PROJECT_ROOT / ".cache"
    output_dir: Path = _PROJECT_ROOT / "outputs"

    # Gemini API Settings
    gemini_api_key: Optional[str] = os.getenv("GEMINI_API_KEY")
    gemini_model: str = os.getenv("GEMINI_MODEL", "gemini-3.8-flash")

    # Video Pipeline Defaults (for downstream rendering; override via DEFAULT_FPS=15 or 20 for faster runs)
    default_fps: int = max(10, min(60, int(os.getenv("DEFAULT_FPS", "30"))))
    default_width: int = 1920
    default_height: int = 1080

    # Supported Media Formats
    supported_image_exts: FrozenSet[str] = frozenset({".png", ".jpg", ".jpeg", ".webp", ".pdf"})
    supported_audio_exts: FrozenSet[str] = frozenset({".mp3", ".wav", ".m4a", ".aac", ".ogg", ".mpeg", ".mpg"})
    default_pdf_dpi: int = 200

    # Content Detection Thresholds
    # Grayscale threshold to distinguish white background from dark handwriting/diagrams
    whitespace_brightness_threshold: int = 240

    # Handwriting & Annotation Stroke Defaults
    default_underline_width: float = 5.5
    default_highlight_min_width: float = 28.0
    stroke_tilt_deg: float = float(os.getenv("STROKE_TILT_DEG", "-2.2"))
    # Optional sync offset in seconds (0.0 = strictly follow spoken timestamps without artificial lag)
    annotation_sync_delay_sec: float = float(os.getenv("ANNOTATION_SYNC_DELAY_SEC", "0.0"))

    def ensure_directories(self) -> None:
        """Create required runtime directories if they do not already exist."""
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def require_gemini_api_key(self) -> str:
        """Return the Gemini API key or raise an informative ValueError."""
        load_dotenv(_PROJECT_ROOT / ".env", override=True)
        key = os.getenv("GEMINI_API_KEY") or self.gemini_api_key
        if not key or key.strip() == "" or key.strip() == "your_gemini_api_key_here":
            raise ValueError(
                "GEMINI_API_KEY is not configured. Please add your key to '.env' "
                "(copy from .env.example) or export it as an environment variable."
            )
        return key.strip()


# Global default configuration instance
config = AppConfig()
