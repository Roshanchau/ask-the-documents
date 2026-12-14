# Small official Python image; CPU-only (onnxruntime runs the model, no GPU needed).
FROM python:3.12-slim

# No .pyc files, unbuffered logs, no pip cache in the image.
# MODEL_CACHE_DIR is what the app reads; FASTEMBED_CACHE_PATH points fastembed at the same folder.
# Writable app data (vector cache, SQLite answers) lives in /app/data.
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    MODEL_CACHE_DIR=/opt/models \
    FASTEMBED_CACHE_PATH=/opt/models \
    VECTOR_CACHE_DIR=/app/data/vectors \
    ANSWER_CACHE_PATH=/app/data/answers.sqlite3

WORKDIR /app

# Dependencies first: this layer is reused until requirements.txt changes.
COPY requirements.txt .
RUN pip install -r requirements.txt

# Only the files the model download needs, so code edits don't re-download 465 MB.
COPY app/__init__.py app/
COPY app/config/ app/config/
COPY app/embeddings/__init__.py app/embeddings/e5_embedder.py app/embeddings/
COPY scripts/download_model.py scripts/
# chmod: make the model readable by the non-root user (it stays read-only).
RUN python -m scripts.download_model && chmod -R a+rX /opt/models

# From here on, never contact Hugging Face: the model is already in the image.
ENV HF_HUB_OFFLINE=1

# The rest of the app and the documents it answers from.
COPY app/ app/
COPY documents/ documents/

# Non-root user that owns only the data folder; code and model stay read-only.
RUN useradd --create-home --uid 10001 appuser \
    && mkdir -p /app/data \
    && chown appuser /app/data
USER appuser

EXPOSE 8000
CMD ["uvicorn", "app.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
