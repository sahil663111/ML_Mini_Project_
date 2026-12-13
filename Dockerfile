FROM python:3.12-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
    libxrender1 libxext6 libexpat1 \
    && rm -rf /var/lib/apt/lists/*

RUN useradd -m -u 1000 user
WORKDIR /app

COPY requirements-lock.txt requirements.txt ./
RUN pip install --no-cache-dir -r requirements-lock.txt

COPY --chown=user:user backend/ backend/
COPY --chown=user:user frontend/ frontend/
COPY --chown=user:user artifacts/models.joblib artifacts/comparisons.joblib artifacts/report.json artifacts/splits.csv artifacts/

USER user
ENV HOME=/home/user \
    PATH="/home/user/.local/bin:$PATH" \
    MALLOC_ARENA_MAX=2 \
    PYTHONUNBUFFERED=1

EXPOSE 7860
CMD ["sh", "-c", "uvicorn backend.app:app --host 0.0.0.0 --port ${PORT:-7860} --workers 1 --proxy-headers"]
