"""Video Renderer Module for the Automated Annotation System.

Streams progressively rendered handwriting frames directly into an FFmpeg subprocess
via standard input (rawvideo pipe), encoding to a standards-compliant H.264 + AAC
video (.mp4) with YUV420p pixel format and web-ready faststart flags.
"""

from dataclasses import dataclass
import logging
from pathlib import Path
import shutil
import subprocess
import time
from typing import Callable, Optional, Union

from PIL import Image

from src.config import config
from src.handwriting_strokes import generate_handwriting_payload, render_strokes_at_progress
from src.layout_grounder import LayoutGrounder
from src.media_loader import inspect_audio, inspect_image, load_question_image
from src.schemas import AnnotationPlan
from src.timeline_sync import TimelineSynchronizer

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class RenderResult:
    """Detailed summary of the rendered video artifact."""

    output_path: Path
    total_frames: int
    duration_seconds: float
    fps: int
    width: int
    height: int
    file_size_bytes: int
    render_time_seconds: float


def get_ffmpeg_binary() -> str:
    """Locate the FFmpeg executable from system PATH or imageio-ffmpeg package."""
    # 1. System PATH
    sys_ffmpeg = shutil.which("ffmpeg")
    if sys_ffmpeg:
        return sys_ffmpeg

    # 2. imageio-ffmpeg package
    try:
        import imageio_ffmpeg

        exe = imageio_ffmpeg.get_ffmpeg_exe()
        if exe and Path(exe).is_file():
            return exe
    except (ImportError, Exception):
        pass

    raise RuntimeError(
        "FFmpeg executable not found! Please install FFmpeg on your system (e.g. 'brew install ffmpeg') "
        "or install imageio-ffmpeg in your Python environment ('pip install imageio-ffmpeg')."
    )


def render_annotated_video(
    image_path: Union[str, Path],
    audio_path: Union[str, Path],
    plan: AnnotationPlan,
    output_path: Union[str, Path],
    fps: int = 30,
    progress_callback: Optional[Callable[[int, int, float], None]] = None,
) -> RenderResult:
    """Render full animated handwriting video synchronized with narration audio.

    Args:
        image_path: Base question card image.
        audio_path: Narration audio file.
        plan: Validated AnnotationPlan containing explanation steps.
        output_path: Destination path for final .mp4 video.
        fps: Frames per second (default 30).
        progress_callback: Optional hook called with (current_frame, total_frames, elapsed_sec).

    Returns:
        RenderResult with metadata and statistics.
    """
    start_time = time.time()
    ffmpeg_bin = get_ffmpeg_binary()

    valid_img_path = Path(image_path).resolve()
    valid_aud_path = Path(audio_path).resolve()
    target_output_path = Path(output_path).resolve()
    target_output_path.parent.mkdir(parents=True, exist_ok=True)

    # 1. Inspect inputs
    effective_img_path, base_image = load_question_image(valid_img_path)
    img_meta = inspect_image(effective_img_path)
    aud_meta = inspect_audio(valid_aud_path)

    # Cap oversized 2K/4K slides to 1280px max width (720p HD) for fast, low-memory H.264 encoding
    max_render_w = 1280
    if base_image.width > max_render_w:
        scale = float(max_render_w) / float(base_image.width)
        new_w = max_render_w
        new_h = max(2, int(round(base_image.height * scale)))
        base_image = base_image.resize((new_w, new_h), Image.Resampling.LANCZOS)
        # Scale content_bbox proportionally so layout grounding stays exact
        cb = img_meta.content_bbox
        from src.media_loader import ContentBoundingBox
        scaled_cb = ContentBoundingBox(
            x_min=int(round(cb.x_min * scale)),
            y_min=int(round(cb.y_min * scale)),
            x_max=int(round(cb.x_max * scale)),
            y_max=int(round(cb.y_max * scale)),
            content_width=int(round(cb.content_width * scale)),
            content_height=int(round(cb.content_height * scale)),
            whitespace_ratio=cb.whitespace_ratio,
        )
    else:
        scaled_cb = img_meta.content_bbox

    # Ensure width and height are even numbers (required by libx264 YUV420p)
    width, height = base_image.size
    if width % 2 != 0 or height % 2 != 0:
        width = width if width % 2 == 0 else width + 1
        height = height if height % 2 == 0 else height + 1
        base_image = base_image.resize((width, height), Image.Resampling.LANCZOS)

    # 2. Ground steps into pixel layout
    grounder = LayoutGrounder(
        img_width=width,
        img_height=height,
        content_bbox=scaled_cb,
    )
    grounded_steps = grounder.ground_steps(plan.steps)

    # 3. Generate stroke trajectories
    payloads = [generate_handwriting_payload(gs, img_height=height) for gs in grounded_steps]

    # 4. Synchronize timeline
    timeline = TimelineSynchronizer(
        steps=plan.steps,
        audio_duration=aud_meta.duration_seconds,
        fps=fps,
    )
    total_frames = timeline.total_frames
    logger.info(
        "Rendering %s frames at %s FPS (total duration: %.2fs)...",
        total_frames,
        fps,
        aud_meta.duration_seconds,
    )

    # 5. Launch FFmpeg subprocess with rawvideo stdin pipe
    cmd = [
        ffmpeg_bin,
        "-y",  # Overwrite output
        "-f",
        "rawvideo",
        "-vcodec",
        "rawvideo",
        "-s",
        f"{width}x{height}",
        "-pix_fmt",
        "rgb24",
        "-r",
        str(fps),
        "-i",
        "-",  # Read raw frames from stdin
        "-i",
        str(valid_aud_path),  # Input audio
        "-map",
        "0:v:0",
        "-map",
        "1:a:0?",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-tune",
        "stillimage",
        "-crf",
        "21",  # Crisp whiteboard quality with low memory/CPU overhead
        "-threads",
        "2",
        "-pix_fmt",
        "yuv420p",  # Broadest device and browser compatibility
        "-movflags",
        "+faststart",  # Allow instant streaming playback
        "-af",
        "asetpts=PTS-STARTPTS",  # Normalize container audio PTS to 0.000s to match frame 0
        "-c:a",
        "aac",
        "-b:a",
        "192k",
        "-shortest",  # Align video and audio cutoffs cleanly
        str(target_output_path),
    ]

    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )

    # 6. Stream frames into FFmpeg with dirty-frame buffer reuse
    cached_frame_bytes: Optional[bytes] = None

    try:
        for frame_idx in range(total_frames):
            state = timeline.get_frame_state(frame_idx)

            if state.is_dirty or cached_frame_bytes is None:
                # Redraw required
                step_prog_map = timeline.get_step_progress_map(state.timestamp_sec)
                if state.active_step_id is not None:
                    # An active step is writing
                    rendered_frame = render_strokes_at_progress(
                        base_image=base_image,
                        payloads=payloads,
                        active_step_id=state.active_step_id,
                        step_progress=state.active_step_progress,
                        show_pen_tip=True,
                        step_progress_map=step_prog_map,
                    )
                else:
                    # In a pause or concluded
                    rendered_frame = render_strokes_at_progress(
                        base_image=base_image,
                        payloads=payloads,
                        active_step_id=state.highest_completed_step_id,
                        step_progress=1.0,
                        show_pen_tip=False,
                        step_progress_map=step_prog_map,
                    )
                cached_frame_bytes = rendered_frame.tobytes()

            # Pipe RGB frame to FFmpeg
            proc.stdin.write(cached_frame_bytes)

            if progress_callback:
                elapsed = time.time() - start_time
                progress_callback(frame_idx + 1, total_frames, elapsed)

        # Signal end of input frames and collect FFmpeg output
        stdout, stderr = proc.communicate()

        if proc.returncode != 0:
            err_msg = stderr.decode("utf-8", errors="replace")
            raise RuntimeError(f"FFmpeg encoding failed with exit code {proc.returncode}:\n{err_msg}")

    except Exception:
        if proc.poll() is None:
            proc.kill()
        raise

    render_time = time.time() - start_time
    file_size = target_output_path.stat().st_size

    logger.info(
        "Render complete: '%s' (%.1f MB, %.2fs, render time: %.1fs)",
        target_output_path.name,
        file_size / (1024 * 1024),
        aud_meta.duration_seconds,
        render_time,
    )

    return RenderResult(
        output_path=target_output_path,
        total_frames=total_frames,
        duration_seconds=aud_meta.duration_seconds,
        fps=fps,
        width=width,
        height=height,
        file_size_bytes=file_size,
        render_time_seconds=round(render_time, 2),
    )
