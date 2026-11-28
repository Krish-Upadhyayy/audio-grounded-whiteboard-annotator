"""Media loading and metadata inspection module.

Provides utilities to inspect image geometry, aspect ratio, and whitespace bounding
boxes, as well as audio duration, sample rate, and channels using robust fallback strategies
(standard wave module, mutagen, or ffprobe).
"""

from dataclasses import dataclass
import json
from pathlib import Path
import subprocess
from typing import Optional, Tuple, Union
import wave

import numpy as np
from PIL import Image

from src.config import config
from src.validators import CorruptMediaError, validate_audio_file, validate_image_file


@dataclass(frozen=True)
class ContentBoundingBox:
    """Bounding box coordinates for detected non-background content in an image."""
    x_min: int
    y_min: int
    x_max: int
    y_max: int
    content_width: int
    content_height: int
    whitespace_ratio: float  # Percentage of image considered empty/white background (0.0 - 1.0)


@dataclass(frozen=True)
class ImageMetadata:
    """Metadata for an inspected question image."""
    path: Path
    width: int
    height: int
    aspect_ratio: float
    channels: int
    file_size_bytes: int
    content_bbox: Optional[ContentBoundingBox]


@dataclass(frozen=True)
class AudioMetadata:
    """Metadata for an inspected narration audio file."""
    path: Path
    duration_seconds: float
    sample_rate: int
    channels: int
    format: str
    file_size_bytes: int


def render_pdf_page_to_image(
    pdf_path: Union[str, Path],
    page_index: int = 0,
    dpi: int = 200,
) -> Image.Image:
    """Render a specified page of a PDF document to a crisp PIL Image.

    Args:
        pdf_path: Path to the PDF document.
        page_index: 0-indexed page number (default 0).
        dpi: Target rendering DPI (default 200).

    Returns:
        PIL.Image in RGB mode.
    """
    valid_path = validate_image_file(pdf_path)
    try:
        import pypdfium2 as pdfium
        doc = pdfium.PdfDocument(str(valid_path))
        if page_index < 0 or page_index >= len(doc):
            raise CorruptMediaError(
                f"Requested page index {page_index} out of range. "
                f"PDF '{valid_path.name}' has {len(doc)} pages."
            )
        page = doc.get_page(page_index)
        scale = float(dpi) / 72.0
        bitmap = page.render(scale=scale)
        return bitmap.to_pil().convert("RGB")
    except Exception as e:
        if isinstance(e, (ValueError, CorruptMediaError)):
            raise
        raise CorruptMediaError(f"Failed to render page {page_index} of PDF '{valid_path}': {e}") from e


def convert_pdf_to_cached_image(
    pdf_path: Union[str, Path],
    page_index: int = 0,
    dpi: int = 200,
) -> Path:
    """Render a PDF page to a cached PNG image under .cache/."""
    valid_path = Path(pdf_path).resolve()
    config.ensure_directories()
    target_cache = config.cache_dir / f"{valid_path.stem}_p{page_index + 1}_{dpi}dpi.png"
    if not target_cache.is_file():
        img = render_pdf_page_to_image(valid_path, page_index=page_index, dpi=dpi)
        img.save(target_cache, format="PNG")
    return target_cache


def load_question_image(
    image_or_pdf_path: Union[str, Path],
    page_index: int = 0,
    dpi: int = 200,
) -> Tuple[Path, Image.Image]:
    """Load question image from either an image file or a PDF page.

    Returns:
        Tuple of (effective_image_path, PIL_Image).
    """
    valid_path = validate_image_file(image_or_pdf_path)
    if valid_path.suffix.lower() == ".pdf":
        cached_img_path = convert_pdf_to_cached_image(valid_path, page_index=page_index, dpi=dpi)
        img = Image.open(cached_img_path).convert("RGB")
        return cached_img_path, img
    return valid_path, Image.open(valid_path).convert("RGB")


def inspect_image(
    image_path: Union[str, Path],
    page_index: int = 0,
) -> ImageMetadata:
    """Load image or PDF page and extract geometry, aspect ratio, and whitespace layout.

    Identifies the content bounding box (non-white pixels) which informs downstream
    steps where margins exist to overlay simulated handwriting without obscuring
    the original printed question text.

    Args:
        image_path: Path to the target image or PDF file.
        page_index: 0-indexed page number if PDF is supplied (default 0).

    Returns:
        ImageMetadata dataclass instance.

    Raises:
        CorruptMediaError: If image or PDF cannot be read or processed.
    """
    valid_path = validate_image_file(image_path)

    try:
        if valid_path.suffix.lower() == ".pdf":
            pil_img = render_pdf_page_to_image(valid_path, page_index=page_index, dpi=config.default_pdf_dpi)
        else:
            with Image.open(valid_path) as opened_img:
                pil_img = opened_img.convert("RGB")

        width, height = pil_img.size
        channels = len(pil_img.getbands())

        # Convert to grayscale numpy array for whitespace margin analysis
        gray_img = pil_img.convert("L")
        img_array = np.array(gray_img)

        aspect_ratio = round(width / float(height), 4) if height > 0 else 0.0

        # Pixels with intensity below threshold are considered ink/content (text, diagrams)
        content_mask = img_array < config.whitespace_brightness_threshold
        content_pixels = np.sum(content_mask)
        total_pixels = width * height

        content_bbox: Optional[ContentBoundingBox] = None

        if content_pixels > 0:
            # Find bounds of content pixels: rows (y) and cols (x)
            y_indices, x_indices = np.where(content_mask)
            y_min, y_max = int(np.min(y_indices)), int(np.max(y_indices))
            x_min, x_max = int(np.min(x_indices)), int(np.max(x_indices))

            bbox_w = x_max - x_min + 1
            bbox_h = y_max - y_min + 1
            whitespace_ratio = round(1.0 - (float(content_pixels) / float(total_pixels)), 4)

            content_bbox = ContentBoundingBox(
                x_min=x_min,
                y_min=y_min,
                x_max=x_max,
                y_max=y_max,
                content_width=bbox_w,
                content_height=bbox_h,
                whitespace_ratio=whitespace_ratio,
            )
        else:
            # Entirely blank / pure white image
            content_bbox = ContentBoundingBox(
                x_min=0,
                y_min=0,
                x_max=0,
                y_max=0,
                content_width=0,
                content_height=0,
                whitespace_ratio=1.0,
            )

        return ImageMetadata(
            path=valid_path,
            width=width,
            height=height,
            aspect_ratio=aspect_ratio,
            channels=channels,
            file_size_bytes=valid_path.stat().st_size,
            content_bbox=content_bbox,
        )

    except Exception as e:
        if isinstance(e, CorruptMediaError):
            raise
        raise CorruptMediaError(f"Error inspecting image '{valid_path}': {e}") from e


def _inspect_audio_wave(path: Path) -> Optional[AudioMetadata]:
    """Attempt reading audio metadata using Python's standard wave library."""
    if path.suffix.lower() != ".wav":
        return None

    try:
        with wave.open(str(path), "rb") as wf:
            channels = wf.getnchannels()
            sample_rate = wf.getframerate()
            n_frames = wf.getnframes()
            duration = round(float(n_frames) / float(sample_rate), 3) if sample_rate > 0 else 0.0

            return AudioMetadata(
                path=path,
                duration_seconds=duration,
                sample_rate=sample_rate,
                channels=channels,
                format="wav",
                file_size_bytes=path.stat().st_size,
            )
    except Exception:
        return None


def _inspect_audio_mutagen(path: Path) -> Optional[AudioMetadata]:
    """Attempt reading audio metadata using mutagen if installed."""
    try:
        import mutagen  # type: ignore

        audio = mutagen.File(str(path))
        if audio is None or audio.info is None:
            return None

        info = audio.info
        duration = round(float(getattr(info, "length", 0.0)), 3)
        sample_rate = int(getattr(info, "sample_rate", 0))
        channels = int(getattr(info, "channels", 1))
        fmt = path.suffix.lower().lstrip(".")

        return AudioMetadata(
            path=path,
            duration_seconds=duration,
            sample_rate=sample_rate,
            channels=channels,
            format=fmt,
            file_size_bytes=path.stat().st_size,
        )
    except (ImportError, Exception):
        return None


def _inspect_audio_ffprobe(path: Path) -> Optional[AudioMetadata]:
    """Attempt reading audio metadata using ffprobe CLI tool."""
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-show_entries",
        "stream=channels,sample_rate,duration",
        "-show_entries",
        "format=duration",
        "-of",
        "json",
        str(path),
    ]
    try:
        result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=True)
        data = json.loads(result.stdout)

        streams = data.get("streams", [])
        stream = streams[0] if streams else {}
        format_info = data.get("format", {})

        # Duration can be in stream or format
        duration_str = stream.get("duration") or format_info.get("duration") or "0"
        duration = round(float(duration_str), 3)
        sample_rate = int(stream.get("sample_rate", 0))
        channels = int(stream.get("channels", 1))

        return AudioMetadata(
            path=path,
            duration_seconds=duration,
            sample_rate=sample_rate,
            channels=channels,
            format=path.suffix.lower().lstrip("."),
            file_size_bytes=path.stat().st_size,
        )
    except Exception:
        return None


def _inspect_audio_ffmpeg_cli(path: Path) -> Optional[AudioMetadata]:
    """Attempt reading audio metadata using FFmpeg binary stderr stream inspection."""
    import re
    try:
        from src.video_renderer import get_ffmpeg_binary
        ffmpeg_bin = get_ffmpeg_binary()
    except Exception:
        return None

    cmd = [ffmpeg_bin, "-i", str(path)]
    try:
        res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        err = res.stderr

        # Check for presence of an audio stream
        aud_match = re.search(r"Stream\s*#[\d:]+.*Audio:\s*([^,\n]+),\s*(\d+)\s*Hz,\s*([^,\n]+)", err)
        if not aud_match:
            return None

        sample_rate = int(aud_match.group(2))
        ch_str = aud_match.group(3).lower()
        channels = 1 if "mono" in ch_str else (2 if "stereo" in ch_str else 1)

        # Parse Duration: HH:MM:SS.ss
        dur_match = re.search(r"Duration:\s*(\d+):(\d+):([\d\.]+)", err)
        if dur_match:
            h = float(dur_match.group(1))
            m = float(dur_match.group(2))
            s = float(dur_match.group(3))
            duration = round(h * 3600.0 + m * 60.0 + s, 3)
        else:
            duration = 0.0

        return AudioMetadata(
            path=path,
            duration_seconds=duration,
            sample_rate=sample_rate,
            channels=channels,
            format=path.suffix.lower().lstrip("."),
            file_size_bytes=path.stat().st_size,
        )
    except Exception:
        return None


def extract_audio_from_media(
    media_path: Union[str, Path],
    output_audio_path: Optional[Union[str, Path]] = None,
) -> Path:
    """Extract and normalize an audio track from any audio/video container (.mpeg, .mp4, etc.) to 16kHz WAV."""
    from src.video_renderer import get_ffmpeg_binary
    ffmpeg_bin = get_ffmpeg_binary()

    valid_media = Path(media_path).resolve()
    if output_audio_path is None:
        config.ensure_directories()
        out_path = config.cache_dir / f"{valid_media.stem}_extracted_audio.wav"
    else:
        out_path = Path(output_audio_path).resolve()

    cmd = [
        ffmpeg_bin,
        "-y",
        "-i", str(valid_media),
        "-vn",
        "-acodec", "pcm_s16le",
        "-ar", "16000",
        "-ac", "1",
        str(out_path),
    ]
    try:
        subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=True)
        return out_path
    except subprocess.CalledProcessError as e:
        raise CorruptMediaError(f"Failed to extract audio stream from '{valid_media}': {e.stderr}") from e


def inspect_audio(audio_path: Union[str, Path]) -> AudioMetadata:
    """Inspect audio file properties with layered fallback strategies.

    Inspection cascade:
    1. Built-in wave module (fast, zero dependencies, for WAV files)
    2. mutagen library (supports MP3, M4A, AAC, OGG, WAV pure Python)
    3. ffprobe tool (if available on system PATH)
    4. FFmpeg binary stream inspection (supports .mpeg, .mpg, containers)

    Args:
        audio_path: Path to target audio file.

    Returns:
        AudioMetadata dataclass instance.

    Raises:
        CorruptMediaError: If none of the inspection strategies can parse the audio.
    """
    valid_path = validate_audio_file(audio_path)

    # Strategy 1: Wave module (zero deps, works out-of-the-box for .wav)
    meta = _inspect_audio_wave(valid_path)
    if meta is not None:
        return meta

    # Strategy 2: Mutagen
    meta = _inspect_audio_mutagen(valid_path)
    if meta is not None:
        return meta

    # Strategy 3: FFprobe
    meta = _inspect_audio_ffprobe(valid_path)
    if meta is not None:
        return meta

    # Strategy 4: FFmpeg stream parser (robust for .mpeg, .mpg, containers)
    meta = _inspect_audio_ffmpeg_cli(valid_path)
    if meta is not None:
        return meta

    raise CorruptMediaError(
        f"Unable to inspect audio metadata for '{valid_path}'. "
        "Please ensure the file is a valid audio recording containing an active audio stream."
    )
