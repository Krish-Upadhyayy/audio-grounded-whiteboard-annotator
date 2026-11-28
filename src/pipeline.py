"""End-to-End CLI Pipeline for the Physics Wallah Automated Annotation System.

Executes the complete Steps 1 → 4 pipeline:
1. Input validation & media inspection.
2. Multimodal Gemini explanation planning (with SHA-256 disk cache).
3. Collision-free workspace layout grounding & organic handwriting generation.
4. Frame-by-frame rendering and FFmpeg audio/video muxing into a web-ready .mp4.
"""

import argparse
from pathlib import Path
import sys
import time
from typing import Optional, Union

# Ensure project root is in sys.path
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.config import config
from src.gemini_planner import plan_annotations
from src.media_loader import inspect_audio, inspect_image, load_question_image
from src.schemas import AnnotationPlan
from src.validators import validate_inputs
from src.video_renderer import RenderResult, render_annotated_video


def print_progress_bar(current: int, total: int, elapsed: float, prefix: str = "Rendering Video") -> None:
    """Print an in-place CLI progress indicator."""
    percent = (float(current) / float(total)) * 100.0 if total > 0 else 0.0
    fps_speed = current / max(0.001, elapsed)
    bar_length = 30
    filled = int(round(bar_length * current / float(total))) if total > 0 else 0
    bar = "█" * filled + "░" * (bar_length - filled)

    sys.stdout.write(
        f"\r[{prefix}] |{bar}| {current}/{total} frames ({percent:5.1f}%) "
        f"| {elapsed:.1f}s ({fps_speed:.1f} fps)"
    )
    sys.stdout.flush()
    if current >= total:
        sys.stdout.write("\n")


def run_pipeline(
    image_path: Union[str, Path],
    audio_path: Union[str, Path],
    output_video_path: Optional[Union[str, Path]] = None,
    question_text: Optional[str] = None,
    plan_path: Optional[Union[str, Path]] = None,
    pdf_page: int = 1,
    fps: Optional[int] = None,
    force_refresh: bool = False,
    model_name: Optional[str] = None,
) -> RenderResult:
    """Execute the full 4-step pipeline and generate the final synchronized video.

    Args:
        image_path: Path to question image or PDF document.
        audio_path: Path to narration audio.
        output_video_path: Target .mp4 file path.
        question_text: Optional transcribed question prompt.
        plan_path: Optional path to pre-existing plan JSON.
        pdf_page: PDF page number to render (1-indexed, default: 1).
        fps: Target frames per second.
        force_refresh: Bypass cache to query Gemini API directly.
        model_name: Override Gemini model.

    Returns:
        RenderResult with video metadata and timing.
    """
    total_start = time.time()
    config.ensure_directories()

    # Step 1: Input Validation & Media Inspection
    print("[1/4] Validating inputs & inspecting media...")
    valid_img, valid_aud, sanitized_text = validate_inputs(
        image_path=image_path,
        audio_path=audio_path,
        question_text=question_text,
    )

    # Handle PDF document conversion to static page image
    page_idx = max(0, pdf_page - 1)
    if valid_img.suffix.lower() == ".pdf":
        print(f"      Converting PDF page {pdf_page} to high-resolution static image...")
        effective_img, _ = load_question_image(valid_img, page_index=page_idx, dpi=config.default_pdf_dpi)
    else:
        effective_img = valid_img

    img_meta = inspect_image(effective_img)
    aud_meta = inspect_audio(valid_aud)
    print(
        f"      Image: {img_meta.width}x{img_meta.height} | "
        f"Audio: {aud_meta.duration_seconds:.2f}s ({aud_meta.sample_rate}Hz, {aud_meta.format})"
    )

    # Default output path if not specified
    if output_video_path is None:
        target_output = config.output_dir / "annotated_solution.mp4"
    else:
        target_output = Path(output_video_path)

    # Step 2: Gemini Explanation Planning & Caching
    print("[2/4] Planning explanation steps with Gemini (checking disk cache)...")
    plan: Optional[AnnotationPlan] = None

    # Check if a custom plan path was supplied or if we can use existing verified plan
    if plan_path and Path(plan_path).is_file():
        import json
        with open(plan_path, "r", encoding="utf-8") as f:
            plan = AnnotationPlan.model_validate(json.load(f))
        print(f"      Plan loaded from file: {Path(plan_path).name} ({len(plan.steps)} steps)")
    else:
        try:
            plan, is_cached = plan_annotations(
                image_path=effective_img,
                audio_path=valid_aud,
                question_text=sanitized_text,
                audio_duration=aud_meta.duration_seconds,
                force_refresh=force_refresh,
                model_name=model_name,
            )
            cache_tag = "DISK CACHE HIT" if is_cached else "LIVE GEMINI API"
            print(f"      Plan retrieved via [{cache_tag}] ({len(plan.steps)} steps)")
        except ValueError as val_err:
            # Only fall back to local sample plan when running the built-in sample question
            fallback_plan = config.output_dir / "annotation_plan.json"
            if effective_img.name == "sample_question.png" and fallback_plan.is_file():
                import json
                print(f"      [i] {val_err}")
                print(f"      [i] Falling back to pre-verified plan in '{fallback_plan.name}' for sample asset...")
                with open(fallback_plan, "r", encoding="utf-8") as f:
                    plan = AnnotationPlan.model_validate(json.load(f))
            else:
                raise

    print(f"      Summary: {plan.question_summary[:70]}...")

    # Step 3 & 4: Timeline Synchronization, Stroke Generation, and FFmpeg Rendering
    effective_fps = int(fps) if fps is not None else config.default_fps
    print(f"[3/4] Grounding layout, generating handwriting strokes & setting timeline...")
    print(f"[4/4] Encoding H.264 video + AAC audio into '{target_output.name}' at {effective_fps} FPS...")

    def on_progress(curr: int, total: int, elapsed: float) -> None:
        print_progress_bar(curr, total, elapsed)

    result = render_annotated_video(
        image_path=effective_img,
        audio_path=valid_aud,
        plan=plan,
        output_path=target_output,
        fps=effective_fps,
        progress_callback=on_progress,
    )

    pipeline_time = time.time() - total_start
    print("\n" + "=" * 76)
    print(f" VIDEO RENDER COMPLETE: {result.output_path.name}")
    print("=" * 76)
    print(f"  • Destination:       {result.output_path}")
    print(f"  • Resolution:        {result.width} x {result.height}")
    print(f"  • Frame Rate:        {result.fps} FPS")
    print(f"  • Total Frames:      {result.total_frames}")
    print(f"  • Video Duration:    {result.duration_seconds:.2f} seconds")
    print(f"  • Output File Size:  {result.file_size_bytes / (1024 * 1024):.2f} MB")
    print(f"  • Encoding Time:     {result.render_time_seconds:.2f}s (Speed: {result.total_frames / max(0.01, result.render_time_seconds):.1f} fps)")
    print(f"  • Total Pipeline:    {pipeline_time:.2f}s")
    print("=" * 76)

    return result


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Physics Wallah Automated Annotation System - Full Video Pipeline (Steps 1-4)"
    )
    parser.add_argument("--image", type=str, default=None, help="Path to question image or PDF document file")
    parser.add_argument("--pdf-page", type=int, default=1, help="PDF page number to process (1-indexed, default: 1)")
    parser.add_argument("--audio", type=str, default=None, help="Path to narration audio or MPEG file")
    parser.add_argument("--question-text", type=str, default=None, help="Optional text of the question")
    parser.add_argument("--plan", type=str, default=None, help="Optional pre-existing annotation plan JSON file")
    parser.add_argument("--output", type=str, default=None, help="Path to output .mp4 video")
    parser.add_argument("--fps", type=int, default=config.default_fps, help="Frames per second (default from config/DEFAULT_FPS)")
    parser.add_argument("--force-refresh", action="store_true", help="Bypass API cache and query Gemini directly")
    parser.add_argument("--model", type=str, default=None, help="Override Gemini model name")
    args = parser.parse_args()

    # Default to synthetic test assets if none supplied
    img_path = Path(args.image) if args.image else config.cache_dir / "sample_question.png"
    aud_path = Path(args.audio) if args.audio else config.cache_dir / "sample_narration.wav"

    if not img_path.is_file() or not aud_path.is_file():
        from verify_step1 import create_sample_narration_audio, create_sample_question_image
        config.ensure_directories()
        create_sample_question_image(img_path)
        create_sample_narration_audio(aud_path)

    run_pipeline(
        image_path=img_path,
        audio_path=aud_path,
        output_video_path=args.output,
        question_text=args.question_text,
        plan_path=args.plan,
        pdf_page=args.pdf_page,
        fps=args.fps,
        force_refresh=args.force_refresh,
        model_name=args.model,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
