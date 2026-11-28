"""Gemini Multimodal Planner Module for the Automated Annotation System.

Interacts with Gemini API via the `google-genai` SDK to generate structured,
timestamped explanation steps and simulated handwriting instructions for Physics Wallah
numericals. Integrates deterministic disk-based caching and post-processing timestamp
clamping.
"""

import json
import logging
import mimetypes
from pathlib import Path
import time
from typing import Any, Callable, Dict, Optional, Tuple, Union

from google import genai
from google.genai import types

from src.cache_manager import cache_manager, generate_cache_key
from src.config import config
from src.media_loader import inspect_audio
from src.schemas import AnnotationPlan, AnnotationStep, StrokeStyle
from src.validators import validate_inputs

logger = logging.getLogger(__name__)

PROMPT_VERSION = "v14_complete_equations_tight_underlines"

SYSTEM_INSTRUCTION = """\
You are an expert Physics Wallah teaching assistant specializing in synchronizing STEM
numericals (Physics, Mathematics, Chemistry, Coordinate Geometry, JEE/NEET) with teacher
voice narration and whiteboard annotations.

Given:
1. A static question card image or PDF page (containing the exact problem statement, numbers, diagram, and options A-D).
2. An audio narration recording of the teacher explaining the solution step-by-step.
3. Optional transcribed or extracted question text.

Your objective is to produce a strictly grounded, chronological explanation plan:
- FIRST, carefully read the exact question, numbers, coordinates, and options from the image AND listen closely to EVERY word of the audio narration.
- Derive steps STRICTLY from what the teacher actually speaks in the audio and what is on the image. NEVER substitute a memorized 2D template or invent/drop variables: if the teacher says 3 coordinates or `z₂ - z₁` (3D), write the exact 3D terms (`z₂ - z₁`, etc.) she speaks; if she says `x, y` (2D), write `x, y`.
- Map every spoken sub-step to its exact audio time window (`start_sec`, `end_sec`) when the teacher actually speaks that sub-step:
  - `spoken_summary`: Concise summary of what the teacher says in that window.
  - `intent`: One of 'underline', 'highlight', 'equation', 'arrow', 'box', 'checkmark', 'note', 'diagram'.
  - `text_or_equation`: Clean, human-readable Unicode math string matching the teacher's exact spoken formula/terms — DO NOT use raw LaTeX backslashes or curly braces (`\\sqrt{}`, `\\frac{}{}`, `^2`, `_1`). Use clean Unicode (`√`, `²`, `³`, `₁`, `₂`, `×`) preserving every spoken variable (`x`, `y`, `z`, `t`, etc.).
  - `diagram_type` & `diagram_spec`: Populated ONLY when `intent == 'diagram'` (otherwise null).
  - `region_hint`: Semantic area ('question_equation', 'option_area', 'right_workspace', 'bottom_workspace', 'custom').
  - `norm_box`: Normalized bounding box [x_min, y_min, x_max, y_max] on a 0–1000 scale.
  - `stroke_style`: Hex color ('#1E88E5' or '#0D47A1' for derivations/equations, '#FB8C00' for underlines/highlights, '#2E7D32' for final answer box or correct option checkmark), stroke_width (3.0 - 4.5), and jitter (0.15 - 0.3). Avoid large red boxes.

CRITICAL RULES:
1. TIGHT SPEECH-SYNCED TIMING (NO LAG): Timestamps MUST be strictly increasing (`start_sec < end_sec`, and `step[i].end_sec <= step[i+1].start_sec`). For every step (including equations and the final answer), set `start_sec` to when the teacher begins speaking that phrase/formula/answer and `end_sec` to right when she finishes speaking that phrase—so writing finishes cleanly with her voice and never lags behind after speech ends.
2. NO PREMATURE ANSWER: Follow the natural teaching sequence:
   (a) underline/identify given coordinates/values ONLY at the exact second each value is spoken ->
   (b) write the formula when the formula is spoken ->
   (c) substitute numbers & simplify step-by-step as spoken ->
   (d) mark/box/checkmark the final answer or correct option ONLY near the end when the teacher actually states the final answer. NEVER reveal or mark the final answer early.
3. SAFE WORKSPACE PLACEMENT: Place `equation` and `note` steps in open blank margins (`right_workspace` or `bottom_workspace`) without overlapping the printed question text or options A-D.
4. MATH/VALUE UNDERLINES ONLY (NO ENGLISH PROSE): `underline` and `highlight` MUST ONLY target mathematical expressions, equations, formulas, individual coordinates/points (emit separate tight steps for each point, e.g. one for `A (1, 2)` and another for `(4, 6)`), or key numerical values—NEVER underline plain English words like "between the points". Carefully check the exact horizontal `x_min, x_max` pixel position of those numbers/symbols on the image so `norm_box` sits strictly under the math/coordinates, with duration `0.35s` to `0.75s` (strictly `< 0.85s`).
5. COMPLETE EQUATIONS ONLY (NO `...` PLACEHOLDERS): NEVER output incomplete or truncated placeholder equations containing `...` or `…` (such as `√((4 - 1)² + ...)`). Always write the complete mathematical expression for each step in full.
6. NATURAL IMPLICATION (`=>`) & CALLOUT ARROWS: Start deduced `equation` steps with `=> ` when inferring a result, and use `intent: "arrow"` for short angled callouts (e.g. pointing from a factor to `t = 0` or `t = 4`) or implication arrows.
7. VOICE-TRIGGERED DIAGRAMS ONLY: Emit `intent: "diagram"` (with `diagram_type` and `diagram_spec`) ONLY when the teacher's audio narration explicitly mentions, sketches, or refers to a figure/diagram (e.g., plotting points on coordinate axes, drawing a triangle, circle, graph, number line, or free-body diagram). Synchronize `start_sec`/`end_sec` to when that figure is spoken and place `norm_box` in an open workspace region (`right_workspace` or `bottom_workspace`). If the narration does NOT call for a diagram, use standard intents and do NOT invent unnecessary diagrams.
8. FINAL ANSWER MUST BE WRITTEN AS AN EQUATION: Always emit the final answer (e.g. `d = 5 units`) as its own `intent: "equation"` step so it is visibly handwritten, followed if needed by a `checkmark` on the correct option. Never put a brand-new final answer inside `intent: "box"` alone without writing it as an `equation` first.
"""


def _is_math_or_value_target(text: Optional[str]) -> bool:
    """Return True if text represents a math expression, equation, coordinate, or numerical value."""
    if not text or not text.strip():
        return True  # Allow if target text wasn't duplicated in text_or_equation
    s = text.strip()
    # Must contain at least one digit, math operator, or math/coordinate punctuation
    return any(ch.isdigit() or ch in "=+-*/^√()[]{}×·÷±≤≥≠≈πθαβΔ₀₁₂₃₄₅₆₇₈₉⁰¹²³⁴⁵⁶⁷⁸⁹" for ch in s)


def sanitize_and_clamp_plan(
    plan: AnnotationPlan,
    audio_duration: float,
    sync_delay_sec: float = 0.0,
) -> AnnotationPlan:
    """Post-process and clamp timestamps and coordinates in an AnnotationPlan.

    Guarantees:
    - Steps are sorted strictly by `start_sec`.
    - `0.0 <= start_sec < end_sec <= audio_duration`.
    - Minimum duration per step is 0.2 seconds.
    - `step_id` is re-indexed monotonically (1, 2, ..., N).
    - `norm_box` coordinates remain clamped in [0, 1000].

    Args:
        plan: Raw AnnotationPlan from Gemini or cache.
        audio_duration: Total audio duration in seconds.

    Returns:
        Sanitized and guaranteed valid AnnotationPlan.
    """
    if audio_duration <= 0.0:
        # Fallback if audio duration could not be determined
        audio_duration = max([s.end_sec for s in plan.steps] + [10.0])

    if not plan.steps:
        return plan

    # 1. Filter out plain-English prose underlines/highlights and sort chronologically
    filtered_steps = [
        s for s in plan.steps
        if not (s.intent in ("underline", "highlight") and not _is_math_or_value_target(s.text_or_equation))
    ]
    if not filtered_steps:
        filtered_steps = list(plan.steps)
    sorted_steps = sorted(filtered_steps, key=lambda s: s.start_sec)

    # Merge incomplete ellipsis ("..." / "…") equation placeholders into the complete following equation
    merged_steps = []
    i = 0
    while i < len(sorted_steps):
        curr = sorted_steps[i]
        curr_txt = (curr.text_or_equation or "").strip()
        if (
            curr.intent in ("equation", "note")
            and ("..." in curr_txt or "…" in curr_txt)
            and i + 1 < len(sorted_steps)
            and sorted_steps[i + 1].intent in ("equation", "note")
        ):
            nxt = sorted_steps[i + 1]
            merged_steps.append(
                nxt.model_copy(update={"start_sec": min(curr.start_sec, nxt.start_sec)})
            )
            i += 2
            continue
        merged_steps.append(curr)
        i += 1
    sorted_steps = merged_steps

    sanitized_steps = []
    prev_end = 0.0

    for idx, step in enumerate(sorted_steps, start=1):
        # Apply positive spoken-sync delay so annotations never lead the teacher's voice
        delayed_start = float(step.start_sec) + max(0.0, float(sync_delay_sec))
        delayed_end = float(step.end_sec) + max(0.0, float(sync_delay_sec))

        # Clamp start_sec strictly monotonic and non-overlapping where duration allows
        max_start = max(0.0, audio_duration - 0.25)
        s_start = max(0.0, min(delayed_start, max_start))
        if prev_end <= max_start and s_start < prev_end:
            s_start = prev_end

        # Clamp end_sec within audio duration:
        # - underline/highlight: crisp sub-second (< 0.85s)
        # - arrow/box/checkmark: brisk 0.4s - 2.0s
        # - equation/note: span the full spoken phrase [start_sec, end_sec] clamped to audio_duration
        raw_end = max(s_start + 0.2, min(delayed_end, audio_duration))
        if step.intent in ("underline", "highlight"):
            fast_dur = max(0.30, min(0.75, raw_end - s_start))
            s_end = min(audio_duration, s_start + fast_dur)
        elif step.intent in ("arrow", "box", "checkmark"):
            mark_dur = max(0.40, min(2.00, raw_end - s_start))
            s_end = min(audio_duration, s_start + mark_dur)
        else:
            s_end = raw_end
        if s_end <= s_start:
            s_end = min(audio_duration, s_start + 0.2)

        # Clamp bounding box coordinates
        x_min, y_min, x_max, y_max = step.norm_box
        x_min = max(0.0, min(1000.0, float(x_min)))
        x_max = max(0.0, min(1000.0, float(x_max)))
        y_min = max(0.0, min(1000.0, float(y_min)))
        y_max = max(0.0, min(1000.0, float(y_max)))

        if x_min > x_max:
            x_min, x_max = x_max, x_min
        if y_min > y_max:
            y_min, y_max = y_max, y_min

        cleaned_box = [round(x_min, 1), round(y_min, 1), round(x_max, 1), round(y_max, 1)]

        # If a 'box' step carries a brand-new answer text not yet written by prior steps,
        # promote it to 'equation' so the final answer is visibly rendered instead of dropped.
        effective_intent = step.intent
        if step.intent == "box" and step.text_or_equation:
            prior_texts = {
                (ps.text_or_equation or "").strip()
                for ps in sanitized_steps
                if ps.intent in ("equation", "note")
            }
            if step.text_or_equation.strip() not in prior_texts:
                effective_intent = "equation"

        sanitized_step = AnnotationStep(
            step_id=idx,
            start_sec=round(s_start, 2),
            end_sec=round(s_end, 2),
            spoken_summary=step.spoken_summary.strip(),
            intent=effective_intent,
            text_or_equation=step.text_or_equation.strip() if step.text_or_equation else None,
            diagram_type=step.diagram_type,
            diagram_spec=step.diagram_spec,
            region_hint=step.region_hint,
            norm_box=cleaned_box,
            stroke_style=step.stroke_style or StrokeStyle(),
        )

        sanitized_steps.append(sanitized_step)
        prev_end = sanitized_step.end_sec

    return AnnotationPlan(
        question_summary=plan.question_summary.strip(),
        problem_type=plan.problem_type,
        steps=sanitized_steps,
    )


def plan_annotations(
    image_path: Union[str, Path],
    audio_path: Union[str, Path],
    question_text: Optional[str] = None,
    audio_duration: Optional[float] = None,
    force_refresh: bool = False,
    model_name: Optional[str] = None,
    status_callback: Optional[Callable[[str], None]] = None,
) -> Tuple[AnnotationPlan, bool]:
    """Generate or retrieve a cached AnnotationPlan for the given image and audio narration.

    Workflow:
    1. Validate input media files.
    2. Determine audio duration if not passed.
    3. Compute deterministic SHA-256 cache key based on file contents and prompt version.
    4. Return cached plan immediately if present (saving API costs).
    5. Otherwise, upload audio using `google-genai` Files API and generate structured JSON.
    6. Post-process, sanitize/clamp timestamps against audio duration, and persist to cache.

    Args:
        image_path: Path to question image.
        audio_path: Path to teacher audio narration.
        question_text: Optional text/transcript of question.
        audio_duration: Audio duration in seconds (computed automatically if omitted).
        force_refresh: If True, bypass cache and query Gemini API directly.
        model_name: Gemini model ID override (defaults to config.gemini_model).

    Returns:
        Tuple of (AnnotationPlan, is_cached: bool).
    """
    valid_image, valid_audio, sanitized_text = validate_inputs(
        image_path=image_path,
        audio_path=audio_path,
        question_text=question_text,
    )

    if audio_duration is None or audio_duration <= 0.0:
        audio_meta = inspect_audio(valid_audio)
        audio_duration = audio_meta.duration_seconds

    from dotenv import load_dotenv
    import os
    load_dotenv(config.project_root / ".env", override=True)
    effective_model = model_name or os.getenv("GEMINI_MODEL") or config.gemini_model
    try:
        effective_delay = max(0.0, min(1.0, float(os.getenv("ANNOTATION_SYNC_DELAY_SEC", str(config.annotation_sync_delay_sec)))))
    except ValueError:
        effective_delay = config.annotation_sync_delay_sec

    # If the question card is a PDF, render page to high-res PNG
    if valid_image.suffix.lower() == ".pdf":
        from src.media_loader import load_question_image
        effective_image_path, _ = load_question_image(valid_image)
    else:
        effective_image_path = valid_image

    img_bytes = effective_image_path.read_bytes()
    aud_bytes = valid_audio.read_bytes()

    # Extra parameters affecting cache key
    extra_params: Dict[str, Any] = {
        "question_text": sanitized_text or "",
        "audio_duration": round(audio_duration, 2),
    }

    cache_key = generate_cache_key(
        image_bytes=img_bytes,
        audio_bytes=aud_bytes,
        prompt_or_version=PROMPT_VERSION,
        model_name=effective_model,
        extra_params=extra_params,
    )

    # 1. Check disk cache first
    if not force_refresh and cache_manager.has(cache_key):
        cached_data = cache_manager.get(cache_key)
        if cached_data:
            try:
                plan = AnnotationPlan.model_validate(cached_data)
                sanitized_plan = sanitize_and_clamp_plan(
                    plan,
                    audio_duration,
                    sync_delay_sec=effective_delay,
                )
                logger.info("Cache hit for plan with key: %s", cache_key)
                return sanitized_plan, True
            except Exception as e:
                logger.warning("Failed to validate cached plan: %s. Re-querying API.", e)

    # 2. Call Gemini API via google-genai SDK (90s HTTP timeout to avoid infinite hangs)
    api_key = config.require_gemini_api_key()
    client = genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(timeout=120_000),
    )

    # Determine image MIME type
    mime_type, _ = mimetypes.guess_type(str(effective_image_path))
    if not mime_type or not mime_type.startswith("image/"):
        mime_type = "image/png"

    # Upload audio file to Gemini Files API (convert .mpeg/.mpg to clean WAV for reliable MIME support)
    upload_audio_path = valid_audio
    if valid_audio.suffix.lower() in (".mpeg", ".mpg"):
        if status_callback:
            status_callback("[2/4] Converting MPEG narration to WAV for Gemini upload...")
        from src.media_loader import extract_audio_from_media
        upload_audio_path = extract_audio_from_media(valid_audio)

    if status_callback:
        status_callback("[2/4] Uploading narration audio to Gemini...")
    logger.info("Uploading audio file '%s' to Gemini Files API...", upload_audio_path.name)
    uploaded_audio = client.files.upload(file=str(upload_audio_path))

    try:
        user_prompt = (
            f"Analyze the attached question card image and listen carefully to the accompanying teacher audio narration.\n"
            f"Total audio duration: {audio_duration:.2f} seconds.\n"
        )
        if sanitized_text:
            user_prompt += f"Optional Question Hint/Text:\n{sanitized_text}\n"

        user_prompt += (
            "\nProduce a strictly chronological annotation plan for THIS exact question and THIS audio narration:\n"
            "1. Read the exact question, numbers, and options from the image.\n"
            "2. Time each step to the exact seconds it is spoken across 0.0s to "
            f"{audio_duration:.2f}s (underline given info -> write formula -> substitute & solve -> mark final answer ONLY at the end when spoken).\n"
            "3. Place equations cleanly in open right_workspace or bottom_workspace margins without overlapping text or options."
        )

        # Downscale oversized images only for the Gemini API payload (keeps full res for video rendering)
        api_img_bytes = img_bytes
        api_mime_type = mime_type
        try:
            import io
            from PIL import Image
            with Image.open(io.BytesIO(img_bytes)) as pil_im:
                if pil_im.width > 1280 or pil_im.height > 1280:
                    resized = pil_im.convert("RGB")
                    resized.thumbnail((1280, 1280), Image.Resampling.LANCZOS)
                    buf = io.BytesIO()
                    resized.save(buf, format="JPEG", quality=88)
                    api_img_bytes = buf.getvalue()
                    api_mime_type = "image/jpeg"
        except Exception:
            pass

        image_part = types.Part.from_bytes(data=api_img_bytes, mime_type=api_mime_type)

        if status_callback:
            status_callback(f"[2/4] Waiting for {effective_model} to align audio & image (may take 10-25s)...")
        logger.info("Invoking Gemini model '%s' with structured JSON schema...", effective_model)
        
        # Robust execution with exponential backoff for 429 free-tier rate limits
        max_retries = 3
        backoff_delay = 2.0
        response = None

        for attempt in range(1, max_retries + 1):
            try:
                response = client.models.generate_content(
                    model=effective_model,
                    contents=[
                        image_part,
                        uploaded_audio,
                        user_prompt,
                    ],
                    config=types.GenerateContentConfig(
                        system_instruction=SYSTEM_INSTRUCTION,
                        response_mime_type="application/json",
                        response_schema=AnnotationPlan,
                        temperature=0.2,
                        max_output_tokens=4096,
                        thinking_config=types.ThinkingConfig(thinking_budget=0),
                    ),
                )
                break
            except Exception as exc:
                err_str = str(exc).lower()
                is_rate_limit = "429" in err_str or "resource_exhausted" in err_str or "quota" in err_str
                is_transient = (
                    "503" in err_str
                    or "504" in err_str
                    or "deadline" in err_str
                    or "timed out" in err_str
                    or "unavailable" in err_str
                    or "high demand" in err_str
                    or "500" in err_str
                    or "internal" in err_str
                )
                if (is_rate_limit or is_transient) and attempt < max_retries:
                    wait_time = backoff_delay * (2 ** (attempt - 1))
                    if status_callback:
                        reason = "rate limit (429)" if is_rate_limit else "high demand (503)"
                        status_callback(f"[2/4] Gemini {reason}, retrying in {wait_time:.0f}s (attempt {attempt}/{max_retries})...")
                    logger.warning(
                        "Gemini transient error (%s). Backing off for %.1fs (attempt %d/%d)...",
                        exc,
                        wait_time,
                        attempt,
                        max_retries,
                    )
                    time.sleep(wait_time)
                elif is_transient or is_rate_limit:
                    # Dynamically discover available fallback models via ListModels (per-model quotas/demand)
                    candidate_models = []
                    skip_tokens = ("tts", "image", "robotics", "computer-use", "embedding", "aqa", "live")
                    try:
                        for m in client.models.list():
                            m_name = getattr(m, "name", "") or ""
                            short_name = m_name.replace("models/", "")
                            low = short_name.lower()
                            methods = getattr(m, "supported_actions", None) or getattr(m, "supported_generation_methods", None) or []
                            if (
                                short_name
                                and short_name != effective_model
                                and "gemini" in low
                                and not any(tok in low for tok in skip_tokens)
                                and ("flash" in low or "pro" in low)
                            ):
                                if not methods or any("generateContent" in str(act) for act in methods):
                                    candidate_models.append(short_name)
                    except Exception:
                        pass

                    # Prefer flash models first, then pro models
                    candidate_models.sort(key=lambda n: (0 if "flash" in n.lower() else 1, n))

                    last_exc = exc
                    reason_tag = "429 rate limit" if is_rate_limit else "503 high demand"
                    for fb_model in candidate_models[:5]:
                        try:
                            if status_callback:
                                status_callback(f"[2/4] {effective_model} hit {reason_tag}; trying {fb_model}...")
                            logger.warning("Primary model %s hit %s; trying %s", effective_model, reason_tag, fb_model)
                            response = client.models.generate_content(
                                model=fb_model,
                                contents=[
                                    image_part,
                                    uploaded_audio,
                                    user_prompt,
                                ],
                                config=types.GenerateContentConfig(
                                    system_instruction=SYSTEM_INSTRUCTION,
                                    response_mime_type="application/json",
                                    response_schema=AnnotationPlan,
                                    temperature=0.2,
                                    max_output_tokens=4096,
                                    thinking_config=types.ThinkingConfig(thinking_budget=0),
                                ),
                            )
                            break
                        except Exception as fb_exc:
                            last_exc = fb_exc
                            continue
                    if response is not None:
                        break
                    if is_rate_limit:
                        raise RuntimeError(
                            f"Gemini API free-tier rate limit reached (429) across primary and fallback models: {last_exc}\n"
                            "Tip: Wait ~60 seconds for your per-minute quota to reset, then click Generate again."
                        ) from last_exc
                    raise RuntimeError(
                        f"Gemini model '{effective_model}' is currently experiencing high demand (503) and fallback models failed: {last_exc}"
                    ) from last_exc
                else:
                    raise


        response_text = response.text
        if not response_text:
            raise RuntimeError("Gemini returned an empty response.")

        raw_dict = json.loads(response_text)
        plan = AnnotationPlan.model_validate(raw_dict)

        # 3. Sanitize and clamp timestamps (with post-speech delay so strokes never lead speech)
        sanitized_plan = sanitize_and_clamp_plan(
            plan,
            audio_duration,
            sync_delay_sec=effective_delay,
        )

        # 4. Cache sanitized plan to disk
        cache_manager.set(
            cache_key=cache_key,
            data=sanitized_plan.model_dump(),
            metadata={
                "model": effective_model,
                "prompt_version": PROMPT_VERSION,
                "audio_duration": audio_duration,
                "image_name": valid_image.name,
                "audio_name": valid_audio.name,
            },
        )
        logger.info("Successfully generated and cached AnnotationPlan (%s steps)", len(sanitized_plan.steps))
        return sanitized_plan, False

    finally:
        # Clean up uploaded audio from Gemini remote storage
        try:
            client.files.delete(name=uploaded_audio.name)
            logger.debug("Cleaned up remote file: %s", uploaded_audio.name)
        except Exception as cleanup_err:
            logger.debug("Note: remote file cleanup skipped or errored: %s", cleanup_err)
