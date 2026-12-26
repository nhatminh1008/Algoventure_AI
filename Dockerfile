# Use a private image pinned by digest to keep trained models out of Git.
ARG MODEL_IMAGE
FROM ${MODEL_IMAGE} AS models

FROM python:3.11-slim-bookworm
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    AI_ALLOW_EXPERIMENTAL=true \
    AI_MODEL_REGISTRY=/app/registry.queue-local.json \
    AI_GAME_COMPLETION_MODEL=/app/.runtime/game-completion-20261130-214532/action-history/model.json

COPY requirements.lock.txt ./
RUN python -m pip install --no-cache-dir --requirement requirements.lock.txt
COPY --from=models /app/.runtime/ ./.runtime/
COPY --from=models /app/verify-models.py ./
COPY *.py registry.queue-local.json ./
COPY research/bubble_state_features.py research/completion_features.py ./research/

USER 65532:65532
RUN python verify-models.py
CMD ["python", "-m", "uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
