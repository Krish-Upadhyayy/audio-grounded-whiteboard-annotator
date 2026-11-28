FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    GRADIO_ANALYTICS_ENABLED=False \
    GRADIO_SERVER_NAME=0.0.0.0

# Install FFmpeg, OpenCV runtime libs, and clean cross-platform fonts
RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    libgl1 \
    libglib2.0-0 \
    fonts-dejavu-core \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .

# Install core + Gradio 4 stack first, then google-genai (avoids websockets<13 vs >=13 resolver conflict)
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir \
        "python-dotenv>=1.0.0" \
        "Pillow>=10.0.0" \
        "numpy>=1.24.0" \
        "opencv-python-headless>=4.8.0" \
        "mutagen>=1.47.0" \
        "imageio-ffmpeg>=0.5.0" \
        "pypdfium2>=4.0.0" \
        "pydantic>=2.0.0" \
        "huggingface_hub<0.26.0" \
        "fastapi<0.113.0" \
        "starlette<0.39.0" \
        "gradio>=4.0.0,<5.0.0" && \
    pip install --no-cache-dir "google-genai>=1.0.0" "websockets>=13.0.0"

COPY . .

# Ensure runtime directories exist
RUN mkdir -p /app/.cache /app/outputs

EXPOSE 7860

CMD ["python3", "app.py"]
