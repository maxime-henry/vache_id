FROM ghcr.io/astral-sh/uv:python3.12-bookworm-slim
LABEL org.opencontainers.image.source=https://github.com/maxime-henry/vache_id

WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never
RUN apt-get update && apt-get install -y --no-install-recommends libglib2.0-0 && rm -rf /var/lib/apt/lists/*

# The dependencies' layer only changes with uv.lock, so a code change makes a small image update.
RUN --mount=type=cache,target=/root/.cache/uv \
    --mount=type=bind,source=pyproject.toml,target=pyproject.toml \
    --mount=type=bind,source=uv.lock,target=uv.lock \
    uv sync --locked --no-dev --no-install-project
COPY pyproject.toml uv.lock README.md ./
COPY vache_id ./vache_id
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-dev && .venv/bin/python -c "import cv2, timm, torch, torchvision"

ENV PATH=/app/.venv/bin:$PATH VACHE_ID_DATA=/data VACHE_ID_HOST=0.0.0.0
EXPOSE 8765
CMD ["vache-id"]
