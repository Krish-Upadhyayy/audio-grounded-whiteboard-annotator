#!/usr/bin/env python3
"""Step 1 End-to-End Verification Script.

Generates a realistic synthetic Physics numerical card and narration WAV file,
validates inputs, inspects geometry and whitespace margins, and verifies the
SHA-256 deterministic response cache cycle.
"""

from pathlib import Path
import struct
import sys
import wave

import numpy as np
from PIL import Image, ImageDraw

from src.cache_manager import CacheManager, generate_cache_key_from_files
from src.config import config
from src.media_loader import inspect_audio, inspect_image
from src.validators import validate_inputs


def create_sample_question_image(path: Path) -> Path:
    """Generate a realistic white question card with printed physics text."""
    width, height = 1280, 720
    # Create white canvas
    img = Image.new("RGB", (width, height), color=(255, 255, 255))
    draw = ImageDraw.Draw(img)

    # Draw simulated question box in top portion, leaving the bottom 60% as white margin for handwriting
    draw.rectangle([60, 60, 1220, 260], outline=(40, 40, 40), width=3)
    draw.text((80, 80), "PHYSICS NUMERICAL - KINEMATICS", fill=(20, 20, 20))
    draw.text(
        (80, 130),
        "A car starts from rest (u = 0) and accelerates uniformly at a = 2.5 m/s^2 for t = 8 s.",
        fill=(30, 30, 30),
    )
    draw.text((80, 180), "Find: (i) Final velocity (v), (ii) Total distance traveled (s).", fill=(30, 30, 30))

    img.save(path, format="PNG")
    return path


def create_sample_narration_audio(path: Path) -> Path:
    """Generate a standard 2.5-second 16kHz WAV file."""
    sample_rate = 16000
    duration_s = 2.5
    n_frames = int(sample_rate * duration_s)

    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)  # Mono
        wf.setsampwidth(2)  # 16-bit
        wf.setframerate(sample_rate)
        # 440 Hz gentle sine tone
        t = np.linspace(0, duration_s, n_frames, endpoint=False)
        waveform = (np.sin(2 * np.pi * 440 * t) * 8000).astype(np.int16)
        wf.writeframes(waveform.tobytes())

    return path


def main() -> int:
    print("=" * 70)
    print(" Physics Wallah Automated Annotation System - Step 1 Verification")
    print("=" * 70)

    # 1. Ensure runtime directories
    config.ensure_directories()
    print(f"[✓] Runtime directories initialized:")
    print(f"    - Cache:  {config.cache_dir}")
    print(f"    - Output: {config.output_dir}")

    # 2. Generate sample assets in .cache/ for testing
    sample_img_path = config.cache_dir / "sample_question.png"
    sample_aud_path = config.cache_dir / "sample_narration.wav"

    create_sample_question_image(sample_img_path)
    create_sample_narration_audio(sample_aud_path)
    print(f"[✓] Generated synthetic sample media:")
    print(f"    - Image: {sample_img_path.name} ({sample_img_path.stat().st_size} bytes)")
    print(f"    - Audio: {sample_aud_path.name} ({sample_aud_path.stat().st_size} bytes)")

    # 3. Input Validation
    valid_img, valid_aud, sanitized_q = validate_inputs(
        image_path=sample_img_path,
        audio_path=sample_aud_path,
        question_text=" A car starts from rest... ",
    )
    print(f"[✓] Validation passed for image, audio, and question text.")

    # 4. Media Inspection
    img_meta = inspect_image(valid_img)
    aud_meta = inspect_audio(valid_aud)

    print("\n--- Image Metadata ---")
    print(f"    Dimensions:   {img_meta.width} x {img_meta.height} (Aspect Ratio: {img_meta.aspect_ratio})")
    print(f"    Channels:     {img_meta.channels}")
    if img_meta.content_bbox:
        bbox = img_meta.content_bbox
        print(f"    Content Box:  x=[{bbox.x_min}, {bbox.x_max}], y=[{bbox.y_min}, {bbox.y_max}]")
        print(f"    Whitespace:   {bbox.whitespace_ratio * 100:.1f}% free canvas available for annotations")

    print("\n--- Audio Metadata ---")
    print(f"    Duration:     {aud_meta.duration_seconds} seconds")
    print(f"    Sample Rate:  {aud_meta.sample_rate} Hz")
    print(f"    Channels:     {aud_meta.channels} ({'Mono' if aud_meta.channels == 1 else 'Stereo'})")
    print(f"    Format:       {aud_meta.format}")

    # 5. Deterministic Cache Generation & Storage Test
    prompt_version = "v1-physics-step-breakdown"
    model_name = config.gemini_model
    cache_key = generate_cache_key_from_files(valid_img, valid_aud, prompt_version, model_name)
    print("\n--- Cache Key Generation ---")
    print(f"    Key (SHA-256): {cache_key}")

    cm = CacheManager()
    dummy_gemini_response = {
        "problem_type": "Kinematics 1D",
        "givens": {"u": "0 m/s", "a": "2.5 m/s^2", "t": "8 s"},
        "steps": [
            {
                "step_number": 1,
                "narration_timestamp_range": [0.0, 1.2],
                "latex": "v = u + at",
                "handwriting_text": "v = 0 + (2.5)(8) = 20 m/s",
                "target_zone": "below_question",
            },
            {
                "step_number": 2,
                "narration_timestamp_range": [1.2, 2.5],
                "latex": "s = ut + \\frac{1}{2}at^2",
                "handwriting_text": "s = 0 + 0.5(2.5)(64) = 80 m",
                "target_zone": "below_step_1",
            },
        ],
    }

    # Save to disk
    cached_file = cm.set(
        cache_key,
        dummy_gemini_response,
        metadata={"prompt_version": prompt_version, "model": model_name},
    )
    print(f"[✓] Cached simulated Gemini response to: {cached_file.name}")

    # Retrieve from disk
    cached_data = cm.get(cache_key)
    assert cached_data is not None, "Failed to retrieve cached response!"
    assert len(cached_data["steps"]) == 2, "Cached payload mismatch!"
    print(f"[✓] Cache hit verified: retrieved {len(cached_data['steps'])} numerical steps correctly.")

    print("\n" + "=" * 70)
    print(" ALL STEP 1 CHECKS PASSED SUCCESSFULLY!")
    print("=" * 70)
    return 0


if __name__ == "__main__":
    sys.exit(main())
