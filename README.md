# Automated Annotation System (Physics Wallah)

An AI-powered automated video generation pipeline that synchronizes teacher voice narration with static numerical question cards (images or PDFs). It parses the teacher's derivation steps using multimodal Gemini AI, calculates collision-free spatial whiteboard layouts with clean spacing, and renders an animated, simulated handwritten explanation video muxed into a web-ready `.mp4` file.

---

## 🌟 Key Features

1. **Multimodal Vision + Audio Grounding**:
   - Feeds both the **question card image/PDF** and **teacher narration audio** simultaneously to Gemini (`google-genai` SDK) with strict Pydantic JSON schema constraints so mathematical symbols, coordinates (2D/3D), and steps stay aligned with spoken cues.
2. **Deterministic SHA-256 Response Caching**:
   - Hashes raw media bytes + prompt version + model parameters into `.cache/<hash>.json` to protect free-tier API quota, with `--force-refresh` support for fresh generation.
3. **Collision-Aware Whiteboard Grounding & Clean Spacing**:
   - Places annotations and derivation steps inside safe canvas workspaces with clear vertical breathing room below question underlines, using open whitespace without overlapping printed text, options `(A)–(D)`, or frame edges.
4. **Humanized Simulated Handwriting**:
   - Synthesizes progressive strokes (`0.0 → 1.0`) with subtle tilt (`-2.2°` default via `STROKE_TILT_DEG`), crisp `< 1s` targeted underlines/highlights on spoken points/equations, hand-drawn `=>` & callout arrows, glyph-safe subscripts, organic micro-jitter, smoothstep easing ($S(t) = t^2(3 - 2t)$), and an active pen-tip indicator.
5. **Audio-Synced Pacing & Direct FFmpeg Streaming**:
   - Synchronizes step reveal windows (`[start_sec, end_sec]`) to spoken narration and streams raw RGB24 frames over `stdin` directly into FFmpeg (`H.264` `yuv420p` + `AAC` `192k`) with zero temporary frame files on disk.
6. **Multi-Format Input Support & Interactive UI**:
   - Supports `.png`, `.jpg`, `.jpeg`, `.webp`, and `.pdf` (200 DPI rasterization via `pypdfium2`) for questions, and `.wav`, `.mp3`, `.m4a`, `.aac`, `.ogg`, `.mpeg`, and `.mpg` for narration, via both a Gradio web UI (`app.py`) and CLI (`python -m src.pipeline`).

---

## 🏗️ Architecture & Pipeline Flow

```text
[Question Image / PDF] ──┐
                         ├──> [1. Media Loader & Validators]
[Teacher Narration Audio]┘               │
                                         ▼
                               [2. SHA-256 Cache Check]
                               ├─ Cache Hit ──> [Reuse Cached Plan]
                               └─ Cache Miss ─> [Gemini Multimodal API]
                                         │
                                         ▼
                               [3. Layout Grounder & Spacing]
                               (Safe zones, no overlap, open space)
                                         │
                                         ▼
                               [4. Humanized Stroke & Text Builder]
                               (-2.2° tilt, <1s underlines, jitter, arrows)
                                         │
                                         ▼
                               [5. Timeline Sync & Easing (0.0→1.0)]
                               (Matches spoken narration & final answer)
                                         │
                                         ▼
                               [6. FFmpeg Streaming Renderer (.mp4)]
                               (Rawvideo stdin pipe + H.264 + AAC audio)
```

---

## 📂 Project Structure

```text
PW Project/
├── app.py                             # Interactive Gradio web application
├── requirements.txt                   # Production dependencies
├── .env.example                       # Environment template for GEMINI_API_KEY
├── .gitignore                         # Ignores .venv, .env, .cache, outputs, etc.
├── README.md                          # Project documentation & guide
├── INTERVIEW_NOTES.md                 # Technical interview talking points & deep dive
├── src/
│   ├── __init__.py
│   ├── config.py                      # App configuration, tilt, FPS & safe .env loading
│   ├── validators.py                  # Strict media and text input validators
│   ├── media_loader.py                # Image geometry, PDF rasterizer & audio probe
│   ├── cache_manager.py               # Deterministic disk-based SHA-256 API cache
│   ├── schemas.py                     # Pydantic models (AnnotationPlan, AnnotationStep, DiagramSpec)
│   ├── gemini_planner.py              # Multimodal Gemini planner, retries & model fallback
│   ├── layout_grounder.py             # Coordinate grounding, safe margins & vertical stacking
│   ├── handwriting_strokes.py         # Vector strokes, Unicode math, tilt & progressive reveal
│   ├── timeline_sync.py               # Spoken-cue timeline sync, easing & dirty-frame tracking
│   ├── video_renderer.py              # FFmpeg rawvideo streaming & AAC audio muxer
│   └── pipeline.py                    # End-to-end CLI orchestrator
├── tests/
│   ├── test_validators.py             # File existence, empty files & corrupt header tests
│   ├── test_media_loader.py           # Geometry, aspect ratio & whitespace tests
│   ├── test_cache_manager.py          # Deterministic hashing & atomic cache tests
│   ├── test_schemas_and_planner.py    # Pydantic validation & timestamp clamping tests
│   ├── test_layout_grounder.py        # Workspace collision, underline clearance & stacking tests
│   ├── test_handwriting_strokes.py    # Jitter, Unicode math, glyph safety & wrapping tests
│   ├── test_timeline_sync.py          # Easing curves, sub-second underlines & FFmpeg tests
│   ├── test_pdf_and_mpeg.py           # PDF page rendering & MPEG audio extraction tests
│   └── test_pipeline_and_renderer.py  # End-to-end video render & Gradio app initialization tests
├── verify_step1.py                    # Step 1 verification script
├── verify_step2.py                    # Step 2 verification runner
└── verify_step3.py                    # Step 3 handwriting preview generator
```

---

## 🚀 Setup & Installation

### 1. Prerequisites
- **Python**: 3.9+ (tested on Python 3.9, 3.10, 3.11, 3.12).
- **FFmpeg**: System binary (`brew install ffmpeg` on macOS, `sudo apt install ffmpeg` on Linux) or the included `imageio-ffmpeg` static bundle (installed automatically via `requirements.txt`).

### 2. Environment Setup
```bash
# Navigate to the project directory
cd "PW Project"

# Create and activate an isolated virtual environment
python3 -m venv .venv
source .venv/bin/activate

# Upgrade pip and install all required packages
pip install --upgrade pip
pip install -r requirements.txt
```

### 3. API Key Configuration
Copy `.env.example` to `.env` and add your Gemini API key from [Google AI Studio](https://aistudio.google.com/):
```bash
cp .env.example .env
```
Inside `.env`:
```ini
GEMINI_API_KEY=your_gemini_api_key_here
GEMINI_MODEL=gemini-3.8-flash
LOG_LEVEL=INFO
```
*(Optional environment overrides: `DEFAULT_FPS=30`, `STROKE_TILT_DEG=-2.2`, `ANNOTATION_SYNC_DELAY_SEC=0.0`)*

---

## 💻 Usage

### Option A: Interactive Gradio Web Application
Launch the local web server:
```bash
export GRADIO_ANALYTICS_ENABLED=False
python3 app.py
```
Open **http://127.0.0.1:7860** in your browser:
1. Upload a question image or PDF (and set the PDF page number if multi-page) plus teacher narration audio.
2. Optionally customize pen color, jitter intensity, FPS (`10–60`), or **Force Re-query Gemini API** in **Style & Rendering Controls**.
3. Click **Generate Annotated Video** and play or download the synchronized `.mp4`.

### Option B: Command-Line Interface (CLI)
```bash
# Run with built-in sample assets
python3 -m src.pipeline

# Run with custom question image/PDF and narration audio
python3 -m src.pipeline \
  --image path/to/question.pdf \
  --pdf-page 1 \
  --audio path/to/narration.mpeg \
  --output outputs/my_solution.mp4 \
  --fps 30 \
  --force-refresh
```

#### CLI Flags
- `--image`: Path to question card image or PDF (`PNG`, `JPG`, `WebP`, `PDF`).
- `--pdf-page`: PDF page number to render (1-indexed, default: `1`).
- `--audio`: Path to teacher narration audio (`WAV`, `MP3`, `M4A`, `AAC`, `OGG`, `MPEG`, `MPG`).
- `--question-text`: Optional text or hints for the question.
- `--output`: Output `.mp4` path (default: `outputs/annotated_solution.mp4`).
- `--fps`: Target video frame rate (default from `DEFAULT_FPS` or `30`).
- `--force-refresh`: Bypass the SHA-256 disk cache and query Gemini directly.
- `--plan`: Optional path to a pre-existing annotation plan JSON file.

---

## 🧪 Running Automated Tests

Run the full test suite (**52 unit and integration tests**):
```bash
pytest -v
```
Or with `unittest`:
```bash
python3 -m unittest discover tests -v
```

---

## ☁️ Render Deployment

The repository includes a production-ready [Dockerfile](Dockerfile) and [render.yaml](render.yaml) for one-click deployment on **Render**:

1. **Create a Web Service on Render**:
   - Connect your GitHub repository (`audio-grounded-whiteboard-annotator`).
   - Render automatically detects the `Dockerfile` (includes `ffmpeg`, `libgl1`, and `fonts-dejavu-core`) or `render.yaml` Blueprint.
   - `app.py` binds to `0.0.0.0` and reads `$PORT` automatically (falling back to `7860` locally).
2. **Configure Environment Variables in Render Dashboard**:
   - `GEMINI_API_KEY` *(Required — paste your Google AI Studio key)*
   - `GEMINI_MODEL` *(Default: `gemini-3.8-flash`)*
   - `DEFAULT_FPS` *(Recommended on Render Free Tier: `15` or `20` for faster rendering)*
   - `STROKE_TILT_DEG` *(Default: `-2.2`)*
   - `ANNOTATION_SYNC_DELAY_SEC` *(Default: `0.0`)*
   - `GRADIO_ANALYTICS_ENABLED` *(Set to `False`)*
3. **Free-Tier Rendering & Timeout Notes**:
   - Render's free tier has `512 MB` RAM and spins down after inactivity (first request may take ~30–50s to wake).
   - Keeping `DEFAULT_FPS=15` or `20` and using concise audio clips ensures fast H.264/AAC encoding well within request timeouts.

---

## 📄 License
Created for the Physics Wallah internship assignment. Open for academic and engineering evaluation.
