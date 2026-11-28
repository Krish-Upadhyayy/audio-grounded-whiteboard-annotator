# Technical Interview Notes: Physics Wallah Automated Annotation System

This document contains in-depth engineering decisions, mathematical rationale, and architectural trade-offs prepared for the **Physics Wallah Engineering & Internship Evaluation**.

---

## 1. Why Multimodal (Image + Audio) Grounding Beats Audio-Only ASR

### The Core Problem in STEM Education
In traditional speech-to-text (ASR) pipelines like Whisper or standard audio models, physics explanations suffer from severe phonetic ambiguities:
- **Variable Collisions**: A teacher saying *"v is zero"* can be transcribed as *"we is zero"* or *"be is zero"*.
- **Formula Transcriptions**: Spoken words like *"twelve t minus three t squared equals zero"* are frequently transcribed as conversational prose (`"12 t - 3 t 2 = 0"`) rather than clean algebraic equations (`12t - 3t^2 = 0`).
- **Phonetic Near-Homophones**:
  - $u$ (initial velocity) vs. $\mu$ (coefficient of friction) vs. $\nu$ (frequency).
  - $a$ (acceleration) vs. *"eight"* or *"a"*.
  - $\Delta x$ vs. *"delta x"* vs. *"del tax"*.
- **Diagram Referencing**: When a teacher says *"Notice option C has the wrong direction"* or *"Look at the slope here"*, audio-only models have zero spatial context of what or where option C is.

### The Multimodal Advantage
By presenting both the **static question card image** and the **narration audio** simultaneously to Gemini:
1. The model cross-references what the teacher says against what is printed on the screen.
2. If the teacher says *"Starts from rest"*, the model observes the printed text to extract $u = 0\text{ m/s}$.
3. It can locate the exact coordinates of options, formulas, and diagrams for actions like `underline`, `highlight`, `arrow`, or `checkmark`.

---

## 2. Spatial Grounding: Normalized Coordinates & Collision Avoidance

### Why 0–1000 Normalized Coordinate Space?
LLMs are trained extensively on normalized bounding boxes (e.g., `[y_min, x_min, y_max, x_max]` or `[x_min, y_min, x_max, y_max]` in $0–1000$).
- **Resolution Independence**: The model's spatial reasoning remains identical whether the question card is $1280 \times 720$, $1920 \times 1080$, or a mobile screenshot.
- **Conversion Simplicity**: Conversion to pixel space is a clean $O(1)$ scaling operation:
  $$x_{\text{pixel}} = \text{round}\left(\frac{x_{\text{norm}}}{1000} \times W_{\text{image}}\right)$$

### Content-Aware Margin & Whitespace Detection
A key requirement for whiteboard-style video is that **handwriting must never obscure the printed question text or diagram**.
1. In `src/media_loader.py`, the image is converted to grayscale, and non-background pixels ($\text{intensity} < 240$) are thresholded:
   $$\text{ContentMask}(x, y) = I(x, y) < 240$$
2. The bounding box of printed content (`content_bbox`) is computed:
   $$y_{\text{question\_bottom}} = \max(\{y \mid \text{ContentMask}(x, y) = 1\})$$
3. In `src/layout_grounder.py`, the `bottom_workspace` is guaranteed to start with safety padding below $y_{\text{question\_bottom}}$.
4. **Monotonic Equation Stacking**:
   When multiple equation steps appear in the workspace, the grounder dynamically tracks the height and line spacing of previously placed equations:
   $$y_{k} = \max(y_{\text{candidate}}, y_{k-1} + h_{k-1} + \text{line\_spacing})$$
   If any candidate box intersects prior handwriting, it shifts down safely.

---

## 3. Organic Handwriting Physics & Animation

### Avoiding Mechanical "Computer-Drawn" Vectors
Rigid straight lines and instantaneous text reveals look artificial and distracting to students. We implemented two key physical simulation components:

#### A. Micro-Jitter & Natural Hand Wobble
Human hands drawing on a vertical board exhibit low-frequency muscular oscillation and micro-variations.
In `src/handwriting_strokes.py`:
- We subdivide every line segment into $N$ points.
- We apply a sinusoidal wave envelope dampened at stroke start and end (simulating pen touchdown and liftoff stability):
  $$\text{Envelope}(t) = \sin(\pi t)$$
  $$\text{Offset}(t) = \left[A \cdot \sin(2\pi f t + \phi) + \text{noise}(t)\right] \times \text{Envelope}(t) \times \hat{n}_{\perp}$$
- For boxes, we deliberately introduce small **corner overshoots** ($\sim 4–6\text{px}$), reproducing the quick stroke turns of human teachers.

#### B. Hermite Smoothstep Easing
Rather than linear constant-speed interpolation ($p = t$), we apply Hermite cubic smoothstep easing:
$$S(t) = t^2 (3 - 2t) \quad \text{for } t \in [0, 1]$$
- $S'(0) = 0$ (gentle acceleration as pen touches down).
- $S'(1) = 0$ (smooth deceleration into the final dot or lift).
- $S(0.5) = 0.5$ (symmetric velocity profile).

#### C. Real-Time Pen-Tip Stylus Marker
While a step is actively drawing ($0 < \text{progress} < 1$), an illuminated stylus marker tracks the exact tip coordinate $(x_{\text{pen}}, y_{\text{pen}})$. Once the step concludes ($\text{progress} = 1.0$), the pen lifts off and only the completed annotation remains.

---

## 4. Production Engineering & Free-Tier Quota Resiliency

### Deterministic SHA-256 API Caching
Physics Wallah teachers often want to tweak colors, fonts, or video FPS without waiting for or paying for repeated Gemini API queries.
- We generate a 64-character SHA-256 hash digest from:
  $$\text{SHA-256}\Big(\text{len}(I) \,\|\, I \,\|\, \text{len}(A) \,\|\, A \,\|\, \text{prompt\_version} \,\|\, \text{model\_id} \,\|\, \text{params}\Big)$$
- If the exact image and narration audio were processed previously, `cache_manager.py` returns the cached plan in $< 5\text{ms}$.
- Atomic file writing (writing to `.tmp` followed by OS-level `replace`) prevents corrupt reads if the process is terminated mid-write.

### Direct FFmpeg Rawvideo Streaming Pipe
- Traditional implementations save hundreds of PNG frames to a `/tmp` folder and invoke `ffmpeg -i /tmp/frame_%04d.png`.
- On a 10-minute lecture at 30 FPS, that creates **18,000 image files**, causing severe disk I/O bottlenecks and SSD wear.
- Our implementation pipes raw RGB24 frames directly into FFmpeg's `stdin` via `subprocess.Popen`:
  ```bash
  ffmpeg -y -f rawvideo -vcodec rawvideo -s 1280x720 -pix_fmt rgb24 -r 30 -i - -i audio.wav -c:v libx264 -pix_fmt yuv420p -movflags +faststart -c:a aac -b:a 192k output.mp4
  ```
- **Performance**: Encodes at **> 110 FPS** on Apple Silicon M-series hardware (~0.68s for a 2.5s video).
- **Universal Playback**: `-pix_fmt yuv420p` and `-movflags +faststart` ensure the video starts playing instantly in any browser, QuickTime, iOS, Android, or Windows device without buffering the entire file.

### Multi-Format Input Support (PDF & MPEG)
- **PDF Question Documents**:
  - Educational question banks and test papers are overwhelmingly distributed as `.pdf` documents rather than raw PNG images.
  - Using `pypdfium2` (PDFium engine), we render requested pages at 200 DPI into high-resolution RGB canvases, caching them on disk under `.cache/` to eliminate duplicate rendering.
  - Page selection is parameterized both via CLI (`--pdf-page`) and the Gradio UI.
- **MPEG Narration Containers**:
  - Narration files may come as `.mpeg` or `.mpg` streams (e.g. exported lectures, MPEG audio/video streams).
  - The pipeline supports layered inspection (wave $\to$ mutagen $\to$ ffprobe $\to$ FFmpeg CLI stderr regex) to discover stream sample rate and duration, and automatically binds the audio track via `-map 1:a:0?` in the FFmpeg compositor.

---

## 5. Known Limitations & Future Roadmap

### Current Limitations
1. **Complex Multi-Diagram Ray Optics / Circuit Schematics**:
   - For simple 1D/2D mechanics, bounding boxes and formulas work cleanly.
   - For dense geometric optics (ray tracing through multiple lenses) or multi-loop Kirchhoff circuits, an LLM bounding box cannot represent angled ray trajectories with exact optical focal point snapping.
2. **Extreme Font Density**:
   - If a question card occupies 85% of the screen height, workspace margins become tight, requiring smaller fonts ($20\text{px}$) or multi-column stacking.

### Engineering Roadmap
1. **Vector Diagram Parsing**:
   - Integrate vector primitive extraction (circles, vectors with angles $\vec{v} = v_x \hat{i} + v_y \hat{j}$) to animate Free-Body Diagrams (FBDs) dynamically.
2. **Full LaTeX MathJax/KaTeX Path Tracing**:
   - Render complex LaTeX expressions ($2\times 2$ matrices, integrals with upper/lower limits $\int_{0}^{\pi} \sin(x)dx$) into SVG stroke paths for true stroke-by-stroke math calligraphy.
3. **Interactive Web Canvas**:
   - Allow teachers in the Gradio UI to click and drag to reposition or re-time any annotation step before triggering the final FFmpeg render.
