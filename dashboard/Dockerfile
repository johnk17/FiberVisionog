# Optional CPU-serving package only. Training and GPU/MPS execution stay on host/Colab.
FROM node:22-slim AS frontend
WORKDIR /build
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci
COPY frontend/ ./
RUN npm run build

FROM ghcr.io/astral-sh/uv:python3.11-bookworm-slim
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy YOLO_AUTOINSTALL=false \
    FV_DEVICE=cpu FV_STORAGE=/app/runtime/storage \
    FV_DATABASE_URL=sqlite:////app/runtime/fabricvision.db \
    FV_MODEL=/app/checkpoints/scratch.pt YOLO_CONFIG_DIR=/app/runtime/yolo \
    MPLCONFIGDIR=/app/runtime/matplotlib
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev
COPY backend/ backend/
COPY alembic/ alembic/
COPY alembic.ini ./
COPY --from=frontend /build/dist frontend/dist
RUN useradd --uid 10001 --create-home fabricvision && mkdir -p runtime records checkpoints && chown -R fabricvision:fabricvision /app
USER fabricvision
EXPOSE 8000
# Container interface only. Compose publishes exclusively to host loopback.
CMD ["uv", "run", "--frozen", "uvicorn", "backend.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1", "--ws-max-size", "4194304", "--ws-max-queue", "1", "--limit-concurrency", "16"]
