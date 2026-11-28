"""Input validation module for the Automated Annotation System.

Ensures that user-supplied question images, audio narration files, and optional text
meet file system, format, and content integrity requirements before processing.
"""

from pathlib import Path
from typing import Optional, Set, Tuple, Union
from PIL import Image, UnidentifiedImageError

from src.config import config


class ValidationError(Exception):
    """Base exception for all pipeline input validation errors."""
    pass


class MediaFileNotFoundError(ValidationError, FileNotFoundError):
    """Raised when a media file does not exist on disk."""
    pass


class EmptyFileError(ValidationError):
    """Raised when a media file exists but is 0 bytes."""
    pass


class UnsupportedFormatError(ValidationError):
    """Raised when a file extension is not among supported formats."""
    pass


class CorruptMediaError(ValidationError):
    """Raised when a media file exists but cannot be parsed/decoded."""
    pass


def validate_file_path(
    path: Union[str, Path],
    supported_extensions: Set[str],
    media_type: str = "media",
) -> Path:
    """Validate common file system constraints: existence, type, size, extension.

    Args:
        path: Path to the target file.
        supported_extensions: Set of allowable lowercase file extensions (e.g., {'.png', '.jpg'}).
        media_type: Human-readable label for error messages (e.g., 'image' or 'audio').

    Returns:
        Resolved Path object.

    Raises:
        MediaFileNotFoundError: If the file does not exist or is a directory.
        UnsupportedFormatError: If the file extension is not in supported_extensions.
        EmptyFileError: If the file is 0 bytes in size.
    """
    resolved_path = Path(path).expanduser().resolve()

    if not resolved_path.exists() or not resolved_path.is_file():
        raise MediaFileNotFoundError(
            f"The specified {media_type} file does not exist or is not a regular file: '{path}'"
        )

    ext = resolved_path.suffix.lower()
    if ext not in supported_extensions:
        allowed = ", ".join(sorted(supported_extensions))
        raise UnsupportedFormatError(
            f"Unsupported {media_type} format '{ext}'. Allowed extensions: {allowed}"
        )

    if resolved_path.stat().st_size == 0:
        raise EmptyFileError(
            f"The specified {media_type} file is empty (0 bytes): '{resolved_path}'"
        )

    return resolved_path


def validate_image_file(image_path: Union[str, Path]) -> Path:
    """Validate image or PDF file existence, extension, and header decodability.

    Args:
        image_path: Path to the candidate image or PDF file.

    Returns:
        Resolved Path object.

    Raises:
        MediaFileNotFoundError: If file not found.
        UnsupportedFormatError: If extension unsupported.
        EmptyFileError: If file is 0 bytes.
        CorruptMediaError: If file cannot be parsed or decoded.
    """
    path = validate_file_path(
        image_path,
        supported_extensions=set(config.supported_image_exts),
        media_type="image/document",
    )

    ext = path.suffix.lower()
    if ext == ".pdf":
        try:
            import pypdfium2 as pdfium
            doc = pdfium.PdfDocument(str(path))
            if len(doc) == 0:
                raise CorruptMediaError(f"PDF document '{path}' contains 0 pages.")
        except Exception as e:
            if isinstance(e, CorruptMediaError):
                raise
            raise CorruptMediaError(f"Failed to parse PDF document '{path}'. File may be corrupt: {e}") from e
    else:
        # Perform lightweight header verification without reading full image raster
        try:
            with Image.open(path) as img:
                img.verify()
        except (UnidentifiedImageError, OSError, SyntaxError) as e:
            raise CorruptMediaError(
                f"Failed to decode image file '{path}'. File may be corrupt: {e}"
            ) from e

    return path


def validate_audio_file(audio_path: Union[str, Path]) -> Path:
    """Validate audio file existence, extension, and non-empty size.

    Args:
        audio_path: Path to the candidate audio narration file.

    Returns:
        Resolved Path object.

    Raises:
        MediaFileNotFoundError: If file not found.
        UnsupportedFormatError: If extension unsupported.
        EmptyFileError: If file is 0 bytes.
    """
    return validate_file_path(
        audio_path,
        supported_extensions=set(config.supported_audio_exts),
        media_type="audio",
    )


def validate_question_text(question_text: Optional[str]) -> Optional[str]:
    """Validate and sanitize optional user-supplied question text.

    Args:
        question_text: Raw question prompt text or None.

    Returns:
        Sanitized non-empty string or None if empty/whitespace.
    """
    if question_text is None:
        return None

    cleaned = question_text.strip()
    return cleaned if len(cleaned) > 0 else None


def validate_inputs(
    image_path: Union[str, Path],
    audio_path: Union[str, Path],
    question_text: Optional[str] = None,
) -> Tuple[Path, Path, Optional[str]]:
    """Validate all user inputs for Step 1 in a single call.

    Args:
        image_path: Path to question image.
        audio_path: Path to narration audio.
        question_text: Optional raw question text.

    Returns:
        Tuple of (validated_image_path, validated_audio_path, sanitized_question_text).
    """
    valid_image = validate_image_file(image_path)
    valid_audio = validate_audio_file(audio_path)
    sanitized_text = validate_question_text(question_text)

    return valid_image, valid_audio, sanitized_text
