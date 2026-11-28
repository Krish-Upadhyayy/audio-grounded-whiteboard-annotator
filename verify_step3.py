#!/usr/bin/env python3
"""Step 3 End-to-End Verification and Preview Generation Script.

Loads the sample question image and Step 2 annotation plan, grounds all explanation
steps into collision-free pixel workspace coordinates, generates organic handwriting
strokes, and renders preview PNG images at progress milestones (25%, 50%, 75%, 100%).
"""

import json
from pathlib import Path
import sys

from PIL import Image

from src.config import config
from src.handwriting_strokes import generate_handwriting_payload, render_strokes_at_progress
from src.layout_grounder import LayoutGrounder
from src.media_loader import inspect_image
from src.schemas import AnnotationPlan


def main() -> int:
    print("=" * 76)
    print(" Physics Wallah Automated Annotation System - Step 3 Handwriting Verification")
    print("=" * 76)

    # 1. Ensure runtime directories
    config.ensure_directories()

    # 2. Locate or generate sample question image
    sample_img_path = config.cache_dir / "sample_question.png"
    if not sample_img_path.is_file():
        from verify_step1 import create_sample_question_image
        create_sample_question_image(sample_img_path)

    img_meta = inspect_image(sample_img_path)
    base_image = Image.open(sample_img_path).convert("RGB")
    print(f"[✓] Input Image Loaded: {sample_img_path.name} ({img_meta.width}x{img_meta.height})")
    if img_meta.content_bbox:
        print(f"    Detected question content box: y in [{img_meta.content_bbox.y_min}, {img_meta.content_bbox.y_max}]")

    # 3. Load Annotation Plan from Step 2
    plan_path = config.output_dir / "annotation_plan.json"
    if not plan_path.is_file():
        print("[!] Step 2 annotation_plan.json not found. Running verify_step2.py to generate it...")
        import verify_step2
        verify_step2.main()

    with open(plan_path, "r", encoding="utf-8") as f:
        plan_dict = json.load(f)
    plan = AnnotationPlan.model_validate(plan_dict)
    print(f"[✓] Annotation Plan Loaded ({len(plan.steps)} steps)")

    # 4. Ground Steps into non-colliding pixel boxes
    grounder = LayoutGrounder(
        img_width=img_meta.width,
        img_height=img_meta.height,
        content_bbox=img_meta.content_bbox,
    )
    grounded_steps = grounder.ground_steps(plan.steps)
    print("\n--- Grounded Step Layouts ---")
    for gs in grounded_steps:
        box = gs.pixel_box
        text = gs.step.text_or_equation or gs.step.spoken_summary[:20]
        print(
            f"    Step {gs.step.step_id} [{gs.step.intent:<9}] -> Box: x={box.x}, y={box.y}, "
            f"w={box.w}, h={box.h} | Region: {gs.region_type} | Text: {text}"
        )

    # 5. Generate Handwriting Stroke Payloads
    payloads = [generate_handwriting_payload(gs) for gs in grounded_steps]
    print(f"\n[✓] Generated handwriting payloads for all {len(payloads)} steps.")

    # 6. Render and Save Progressive Visual Previews
    # Milestone A: Step 1 (Underline) complete
    img_step1 = render_strokes_at_progress(
        base_image=base_image,
        payloads=payloads,
        active_step_id=1,
        step_progress=1.0,
        show_pen_tip=False,
    )
    p_step1 = config.output_dir / "preview_step1_underline.png"
    img_step1.save(p_step1)
    print(f"[✓] Saved Step 1 underline preview: {p_step1.name}")

    # Milestone B: Step 2 (First equation) at 50% progressive reveal with active pen tip
    img_step2_50 = render_strokes_at_progress(
        base_image=base_image,
        payloads=payloads,
        active_step_id=2,
        step_progress=0.5,
        show_pen_tip=True,
    )
    p_step2_50 = config.output_dir / "preview_step2_progress_50.png"
    img_step2_50.save(p_step2_50)
    print(f"[✓] Saved Step 2 (50% written + pen tip): {p_step2_50.name}")

    # Milestone C: Step 2 at 100% complete
    img_step2_100 = render_strokes_at_progress(
        base_image=base_image,
        payloads=payloads,
        active_step_id=2,
        step_progress=1.0,
        show_pen_tip=False,
    )
    p_step2_100 = config.output_dir / "preview_step2_progress_100.png"
    img_step2_100.save(p_step2_100)
    print(f"[✓] Saved Step 2 complete: {p_step2_100.name}")

    # Milestone D: All Steps Fully Completed (Underline + Equations + Boxed final answers)
    img_final = render_strokes_at_progress(
        base_image=base_image,
        payloads=payloads,
        active_step_id=len(payloads),
        step_progress=1.0,
        show_pen_tip=False,
    )
    p_final = config.output_dir / "preview_all_steps_completed.png"
    img_final.save(p_final)
    print(f"[✓] Saved All Steps Complete: {p_final.name}")

    print("\n" + "=" * 76)
    print(" ALL STEP 3 HANDWRITING CHECKS & PREVIEWS COMPLETED SUCCESSFULLY!")
    print("=" * 76)
    return 0


if __name__ == "__main__":
    sys.exit(main())
