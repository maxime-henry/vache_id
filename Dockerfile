FROM ghcr.io/astral-sh/uv:python3.12-bookworm-slim

WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never
RUN apt-get update && apt-get install -y --no-install-recommends libglib2.0-0 && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml uv.lock README.md ./
RUN uv sync --locked --no-dev --no-install-project
COPY vache_id ./vache_id
RUN uv sync --locked --no-dev && .venv/bin/python -c "import cv2, timm, torch, torchvision"

ENV PATH=/app/.venv/bin:$PATH VACHE_ID_DATA=/data VACHE_ID_HOST=0.0.0.0
EXPOSE 8765
CMD ["vache-id"]
