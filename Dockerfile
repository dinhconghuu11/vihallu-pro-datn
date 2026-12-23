FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HOST=0.0.0.0 \
    PORT=8055 \
    WORKERS=1 \
    HF_HOME=/root/.cache/huggingface

WORKDIR /app

# System libraries required by LightGBM / PyTorch / scientific wheels
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt /app/requirements.txt
RUN pip install --upgrade pip && pip install -r /app/requirements.txt

# Copy only application code (models & data are mounted as external volumes)
COPY app /app/app
COPY src /app/src

RUN mkdir -p /app/outputs/models /app/data

EXPOSE 8055

CMD ["python", "-m", "uvicorn", "app.server:app", "--host", "0.0.0.0", "--port", "8055", "--workers", "1"]
