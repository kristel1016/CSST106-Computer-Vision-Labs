FROM python:3.11-slim

# System libraries required by OpenCV and PyTorch/Ultralytics
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Hugging Face Spaces runs containers as non-root uid 1000
RUN useradd -m -u 1000 user

WORKDIR /app

ENV HOME=/home/user \
    PYTHONUNBUFFERED=1 \
    MPLCONFIGDIR=/tmp/matplotlib \
    YOLO_CONFIG_DIR=/tmp/ultralytics \
    PORT=7860

COPY --chown=user:user requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r /app/requirements.txt

COPY --chown=user:user . /app

RUN mkdir -p /app/static/uploads /app/static/outputs /tmp/matplotlib /tmp/ultralytics && \
    chown -R user:user /app /tmp/matplotlib /tmp/ultralytics

USER user

# Pre-cache lightweight YOLO weights during image build so Lab 6 loads immediately
RUN python -c "from ultralytics import YOLO; YOLO('yolo11n.pt'); YOLO('yolov8n.pt')" || true

EXPOSE 7860

CMD ["sh", "-c", "gunicorn --bind 0.0.0.0:${PORT:-7860} --workers 1 --threads 2 --timeout 120 app:app"]
