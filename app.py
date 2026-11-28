#!/usr/bin/env python3
"""Gradio Web Application for Physics Wallah Automated Annotation System.

Provides an interactive user interface for uploading static question cards and
teacher narration audio, generating synchronized animated handwriting videos,
inspecting structured Gemini explanation timelines, and adjusting visual styles.
"""

import json
import os
from pathlib import Path
import sys
import time
from typing import Any, Dict, Optional, Tuple

import gradio as gr
import gradio_client.utils
import starlette.templating

# Patch Starlette >= 1.0 TemplateResponse signature for Gradio 4 compatibility
_orig_template_response = starlette.templating.Jinja2Templates.TemplateResponse
def _compat_template_response(self: Any, *args: Any, **kwargs: Any) -> Any:
    if len(args) >= 2 and isinstance(args[0], str) and isinstance(args[1], dict) and "request" in args[1]:
        import inspect
        params = list(inspect.signature(_orig_template_response).parameters.keys())
        if len(params) >= 2 and params[1] == "request":
            return _orig_template_response(self, args[1]["request"], args[0], args[1], *args[2:], **kwargs)
    return _orig_template_response(self, *args, **kwargs)

starlette.templating.Jinja2Templates.TemplateResponse = _compat_template_response

# Patch Pydantic v2 boolean additionalProperties schema handling in Gradio 4
_orig_json_schema_to_python_type = gradio_client.utils._json_schema_to_python_type
def _safe_json_schema_to_python_type(schema: Any, defs: Any = None) -> str:
    if not isinstance(schema, dict):
        return "any"
    try:
        return _orig_json_schema_to_python_type(schema, defs)
    except Exception:
        return "any"

gradio_client.utils._json_schema_to_python_type = _safe_json_schema_to_python_type


# Ensure project root is in sys.path
_PROJECT_ROOT = Path(__file__).resolve().parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.config import config
from src.gemini_planner import plan_annotations
from src.media_loader import inspect_audio, inspect_image, load_question_image
from src.schemas import AnnotationPlan, StrokeStyle
from src.validators import ValidationError, validate_inputs
from src.video_renderer import render_annotated_video


def process_annotation(
    image_file: Optional[str],
    audio_file: Optional[str],
    question_text: Optional[str],
    pdf_page_num: int,
    pen_color_choice: str,
    jitter_intensity: float,
    fps_val: int,
    force_refresh_flag: bool,
    progress: gr.Progress = gr.Progress(track_tqdm=True),
) -> Tuple[Optional[str], Optional[Dict[str, Any]], str]:
    """Execute the full annotation pipeline with live progress reporting for Gradio.

    Returns:
        Tuple of (rendered_video_path, json_plan_dict, status_markdown).
    """
    start_time = time.time()

    # 1. Input Validation
    if not image_file:
        return None, None, "### ❌ Validation Error\nPlease upload a question image or PDF document."
    if not audio_file:
        return None, None, "### ❌ Validation Error\nPlease upload a teacher narration audio or MPEG file."

    progress(0.05, desc="[1/4] Validating media files and inspecting geometry...")
    try:
        valid_img, valid_aud, sanitized_text = validate_inputs(
            image_path=image_file,
            audio_path=audio_file,
            question_text=question_text,
        )

        # Handle PDF document conversion to static page image
        page_idx = max(0, int(pdf_page_num or 1) - 1)
        if valid_img.suffix.lower() == ".pdf":
            effective_img, _ = load_question_image(valid_img, page_index=page_idx, dpi=config.default_pdf_dpi)
        else:
            effective_img = valid_img

        img_meta = inspect_image(effective_img)
        aud_meta = inspect_audio(valid_aud)
    except ValidationError as ve:
        return None, None, f"### ❌ Validation Error\n{ve}"
    except Exception as e:
        return None, None, f"### ❌ Error Inspecting Media\n{e}"

    # 2. Multimodal Planning with Gemini & Disk Cache
    progress(0.25, desc="[2/4] Planning explanation steps with Gemini (checking cache)...")
    plan: Optional[AnnotationPlan] = None
    cache_status_msg = ""

    def on_planner_status(msg: str) -> None:
        if "Converting" in msg:
            progress(0.28, desc=msg)
        elif "Uploading" in msg:
            progress(0.34, desc=msg)
        else:
            progress(0.42, desc=msg)

    try:
        plan, is_cached = plan_annotations(
            image_path=effective_img,
            audio_path=valid_aud,
            question_text=sanitized_text,
            audio_duration=aud_meta.duration_seconds,
            force_refresh=force_refresh_flag,
            status_callback=on_planner_status,
        )
        cache_status_msg = "💾 Retrieved from disk cache (0 API quota used)" if is_cached else "✨ Generated live via Gemini Multimodal API"
    except ValueError as ve:
        # Only treat as missing API key when the error specifically mentions GEMINI_API_KEY
        if "GEMINI_API_KEY" in str(ve):
            fallback_plan = config.output_dir / "annotation_plan.json"
            if effective_img.name == "sample_question.png" and fallback_plan.is_file():
                with open(fallback_plan, "r", encoding="utf-8") as f:
                    plan = AnnotationPlan.model_validate(json.load(f))
                cache_status_msg = "⚠️ Gemini API key not configured; using verified local plan for sample asset"
            else:
                return (
                    None,
                    None,
                    "### ❌ Configuration Error\n`GEMINI_API_KEY` is not configured! Add your key in `.env` (local) or Render **Environment** variables.",
                )
        else:
            return None, None, f"### ❌ AI Planning Error\n{ve}"
    except Exception as exc:
        err_msg = str(exc)
        if "429" in err_msg or "quota" in err_msg.lower():
            return (
                None,
                None,
                "### ❌ Gemini API Rate Limit (429)\nFree-tier rate limit reached. Wait ~60 seconds and try again, or uncheck **Force Re-query** to use cached plans.",
            )
        return None, None, f"### ❌ AI Planning Error\n`{err_msg}`"

    # Apply user-selected style overrides to the plan
    extracted_hex = pen_color_choice.split()[0].strip()
    for step in plan.steps:
        # Preserve specific semantic colors (e.g. green checkmarks or orange underlines), customize main derivations
        if step.intent in ("equation", "note"):
            step.stroke_style = StrokeStyle(
                color=extracted_hex,
                stroke_width=3.2,
                handwriting_jitter=float(jitter_intensity),
            )

    # 3. Grounding & Handwriting Stroke Generation
    progress(0.50, desc="[3/4] Grounding workspace layout and generating handwriting curves...")

    # Destination output path
    timestamp_slug = int(time.time())
    output_video_path = config.output_dir / f"annotated_solution_{timestamp_slug}.mp4"

    # 4. Video Rendering & FFmpeg Muxing
    progress(0.60, desc="[4/4] Streaming video frames to FFmpeg & muxing audio...")

    def on_render_progress(curr: int, total: int, elapsed: float) -> None:
        pct = 0.60 + 0.38 * (curr / max(1, total))
        progress(pct, desc=f"[4/4] Rendering video frames ({curr}/{total})...")

    try:
        render_result = render_annotated_video(
            image_path=effective_img,
            audio_path=valid_aud,
            plan=plan,
            output_path=output_video_path,
            fps=int(fps_val),
            progress_callback=on_render_progress,
        )
    except Exception as render_err:
        return None, None, f"### ❌ Video Rendering Error\n`{render_err}`"

    progress(1.0, desc="Complete! Video ready.")
    total_time = time.time() - start_time

    status_md = f"""\
### 🎬 Video Generation Successful!
- **Status:** {cache_status_msg}
- **Resolution:** `{render_result.width} x {render_result.height}` @ `{render_result.fps} FPS`
- **Total Frames:** `{render_result.total_frames}` frames
- **Video Duration:** `{render_result.duration_seconds:.2f}` seconds (synchronized with audio)
- **Output File Size:** `{render_result.file_size_bytes / (1024 * 1024):.2f} MB`
- **Total Processing Time:** `{total_time:.2f}s` (Render speed: `{render_result.total_frames / max(0.01, render_result.render_time_seconds):.1f} fps`)
"""

    return str(render_result.output_path), plan.model_dump(), status_md


def create_gradio_app() -> gr.Blocks:
    """Build the clean, production-ready Gradio user interface."""
    config.ensure_directories()

    # Ensure sample assets exist for one-click demo
    sample_img_path = config.cache_dir / "sample_question.png"
    sample_aud_path = config.cache_dir / "sample_narration.wav"
    if not sample_img_path.is_file() or not sample_aud_path.is_file():
        try:
            from verify_step1 import create_sample_narration_audio, create_sample_question_image
            create_sample_question_image(sample_img_path)
            create_sample_narration_audio(sample_aud_path)
        except Exception:
            pass

    sample_img = str(sample_img_path)
    sample_aud = str(sample_aud_path)

    custom_theme = gr.themes.Soft(
        primary_hue="blue",
        secondary_hue="slate",
        font=[gr.themes.GoogleFont("Inter"), "sans-serif"],
    )

    with gr.Blocks(title="Physics Wallah - Automated Annotation System", theme=custom_theme) as demo:
        gr.Markdown(
            """\
# 🚀 Physics Wallah - Automated Annotation System
### AI-Powered Audio-Grounded Whiteboard Annotation Pipeline
Upload a static question card and a teacher narration recording. The system aligns explanation steps with Gemini,
grounds them in clear margins, and renders an animated handwritten solution video synchronized to the teacher's voice.
"""
        )

        with gr.Row():
            # Left Column: Inputs & Style Settings
            with gr.Column(scale=5):
                gr.Markdown("### 📥 1. Upload Media Inputs")
                input_image = gr.File(
                    label="Question Card Image or PDF (.png, .jpg, .webp, .pdf)",
                    file_types=[".png", ".jpg", ".jpeg", ".webp", ".pdf"],
                    type="filepath",
                )
                pdf_page_input = gr.Number(
                    value=1,
                    precision=0,
                    minimum=1,
                    step=1,
                    label="PDF Page Number (1-indexed; if PDF is uploaded)",
                )
                input_audio = gr.File(
                    label="Teacher Audio Narration (.wav, .mp3, .m4a, .aac, .ogg, .mpeg, .mpg)",
                    file_types=[".wav", ".mp3", ".m4a", ".aac", ".ogg", ".mpeg", ".mpg"],
                    type="filepath",
                )
                input_text = gr.Textbox(
                    label="Question Text or Problem Hints (Optional)",
                    placeholder="e.g., A car starts from rest with acceleration 2.5 m/s^2 for 8 seconds...",
                    lines=2,
                )

                with gr.Accordion("⚙️ Style & Rendering Controls", open=False):
                    pen_color = gr.Dropdown(
                        label="Primary Handwriting Pen Color",
                        choices=[
                            "#1E88E5 (Physics Wallah Blue)",
                            "#E53935 (Red Accent)",
                            "#FB8C00 (Orange Focus)",
                            "#43A047 (Green Chalk)",
                            "#212121 (Graphite Dark)",
                        ],
                        value="#1E88E5 (Physics Wallah Blue)",
                    )
                    jitter_slider = gr.Slider(
                        minimum=0.0,
                        maximum=0.5,
                        value=0.2,
                        step=0.05,
                        label="Pen Jitter Intensity (Simulated Hand Wobble)",
                    )
                    fps_slider = gr.Slider(
                        minimum=10,
                        maximum=60,
                        value=config.default_fps,
                        step=5,
                        label="Video Frame Rate (FPS)",
                    )
                    force_refresh_chk = gr.Checkbox(
                        label="Force Re-query Gemini API (Bypass SHA-256 Cache)",
                        value=False,
                    )

                generate_btn = gr.Button("⚡ Generate Annotated Video", variant="primary", size="lg")

            # Right Column: Video Output & Timeline Inspection
            with gr.Column(scale=6):
                gr.Markdown("### 📺 2. Generated Video & Explanation Timeline")
                output_video = gr.Video(
                    label="Synchronized Whiteboard Video (.mp4)",
                    autoplay=False,
                )
                status_box = gr.Markdown("Ready to generate. Click **Generate Annotated Video** to begin.")

                with gr.Accordion("📋 Inspect Structured AI Annotation Plan (JSON)", open=False):
                    json_output = gr.JSON(label="Explanation Steps & Bounding Boxes")

        # One-Click Example Row
        if Path(sample_img).is_file() and Path(sample_aud).is_file():
            gr.Markdown("---")
            gr.Markdown("### 💡 Quick Test Example")
            gr.Examples(
                examples=[
                    [
                        sample_img,
                        sample_aud,
                        "A car starts from rest (u = 0) and accelerates uniformly at a = 2.5 m/s^2 for t = 8 s. Find (i) v, (ii) s.",
                        1,
                        "#1E88E5 (Physics Wallah Blue)",
                        0.2,
                        30,
                        False,
                    ]
                ],
                inputs=[
                    input_image,
                    input_audio,
                    input_text,
                    pdf_page_input,
                    pen_color,
                    jitter_slider,
                    fps_slider,
                    force_refresh_chk,
                ],
                label="Click to load pre-verified sample numerical (Kinematics 1D)",
            )

        # Wire Up Button Click (minimal progress avoids duplicate loaders across output components)
        generate_btn.click(
            fn=process_annotation,
            inputs=[
                input_image,
                input_audio,
                input_text,
                pdf_page_input,
                pen_color,
                jitter_slider,
                fps_slider,
                force_refresh_chk,
            ],
            outputs=[output_video, json_output, status_box],
            show_progress="minimal",
        )

    return demo


if __name__ == "__main__":
    app = create_gradio_app()
    port = int(os.getenv("PORT", "7860"))
    server_name = os.getenv("GRADIO_SERVER_NAME", "0.0.0.0")
    print(f"[*] Starting Physics Wallah Annotation System web server on http://{server_name}:{port}...")
    app.launch(server_name=server_name, server_port=port, share=False, show_api=False)
