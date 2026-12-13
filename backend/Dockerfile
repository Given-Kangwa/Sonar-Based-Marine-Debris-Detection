FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    YOLO_AUTOINSTALL=False \
    INFERENCE_DEVICE=cpu

RUN apt-get update \
    && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /opt/marinevision

# Use CPU-only PyTorch wheels; this service does not assume a Render GPU.
RUN python -m pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu \
    torch==2.15.0 torchvision==0.29.0

COPY backend/requirements.txt /opt/marinevision/backend/requirements.txt
RUN python -m pip install --no-cache-dir -r /opt/marinevision/backend/requirements.txt

COPY backend/app /opt/marinevision/backend/app
COPY runs/chain_aware_sampling/completion_to_50_epochs/weights/best.pt \
    /opt/marinevision/runs/chain_aware_sampling/completion_to_50_epochs/weights/best.pt

EXPOSE 10000
CMD ["sh", "-c", "exec uvicorn app.main:app --app-dir /opt/marinevision/backend --host 0.0.0.0 --port ${PORT:-10000}"]
