# WRAF — Wireless Research Agent Framework
# Multi-stage, GPU-capable image that runs IDENTICALLY on a local Docker host, a
# lab GPU node (Docker + NVIDIA Container Toolkit), and UCalgary ARC (converted to
# Singularity from this same image). No code changes between environments — every
# path/host/port is read from a WRAF_* environment variable with a sane default.
#
# The WavesFM model repo is mounted read-only at runtime (WRAF_REPO_PATH); this
# image only carries the Python packages needed to run its training script.

# ---------------------------------------------------------------------------
# Stage 1 — builder: install every dependency into an isolated virtualenv.
# ---------------------------------------------------------------------------
FROM nvidia/cuda:12.1.0-cudnn8-runtime-ubuntu22.04 AS builder

ENV DEBIAN_FRONTEND=noninteractive \
    PIP_NO_CACHE_DIR=1 \
    PYTHONDONTWRITEBYTECODE=1

# Python 3.10 (default on Ubuntu 22.04) + build tooling for any source wheels.
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        python3.10 python3.10-venv python3-pip build-essential ca-certificates \
    && rm -rf /var/lib/apt/lists/*

RUN python3.10 -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"
RUN pip install --upgrade pip setuptools wheel

# torch built against CUDA 12.1 to match the runtime base image. Override the
# CUDA build at build time with e.g.
#   --build-arg TORCH_INDEX_URL=https://download.pytorch.org/whl/cpu
ARG TORCH_INDEX_URL=https://download.pytorch.org/whl/cu121
RUN pip install --no-cache-dir torch==2.5.1 torchvision==0.20.1 --index-url "$TORCH_INDEX_URL"
# WavesFM training-runtime dependencies (pinned from the repo's requirements).
RUN pip install --no-cache-dir \
        timm==1.0.11 h5py==3.10.0 numpy==1.26.4 pandas==2.2.2 \
        scipy==1.13.1 pillow==10.4.0 tqdm==4.67.1
# WRAF's own dependencies (FastAPI, uvicorn, ollama, dotenv, ...).
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

# ---------------------------------------------------------------------------
# Stage 2 — runtime: slim image carrying only the venv + WRAF source.
# ---------------------------------------------------------------------------
FROM nvidia/cuda:12.1.0-cudnn8-runtime-ubuntu22.04 AS runtime

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

# python3.10 runtime, git (branch_manager shells out to it), libgomp1 (OpenMP for
# torch/numpy/scipy). safe.directory '*' avoids "dubious ownership" on the mount.
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        python3.10 git libgomp1 ca-certificates \
    && rm -rf /var/lib/apt/lists/* \
    && git config --global --add safe.directory '*'

# Bring the fully-populated virtualenv across — NO pip at runtime.
COPY --from=builder /opt/venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

# ---- WRAF_* defaults (every one overridable at run time) -------------------
# Task selection, dataset paths, metric, and baselines come from the task YAML
# (wraf/tasks/<task>.yaml) — never from env vars. WRAF_RAW_DATA_PATH is an
# optional override of the YAML's data.raw_path for container-internal mounts.
#
# WRAF_OLLAMA_API_KEY is deliberately NOT set here: a credential must never be
# baked into an image layer (docker history would carry it), and even an EMPTY
# baked value breaks runtime config — python-dotenv refuses to override any
# env var that already exists, so a baked "" silently blocks the .env key.
# Supply it at runtime via --env-file .env (or compose env_file).
ENV WRAF_REPO_PATH=/repo \
    WRAF_WORKSPACE=/wraf_workspace \
    WRAF_RAW_DATA_PATH=/raw_data/rml22 \
    WRAF_WEIGHTS_PATH=/weights/wavesfm-v1p0.pth \
    WRAF_TRAIN_CMD="python main_finetune.py" \
    WRAF_DEVICE=cuda \
    WRAF_OLLAMA_MODEL=gpt-oss:120b \
    WRAF_OLLAMA_HOST=https://ollama.com \
    WRAF_UI_HOST=0.0.0.0 \
    WRAF_UI_PORT=7860 \
    WRAF_OPEN_BROWSER=false \
    WRAF_MAX_CYCLES=5 \
    WRAF_TRAIN_TIMEOUT=14400

WORKDIR /app
COPY wraf/ ./wraf/
COPY wraf_run.py isolation_check.py ./

EXPOSE 7860
VOLUME ["/wraf_workspace"]

ENTRYPOINT ["python", "wraf_run.py"]
CMD ["--repo-path", "/repo"]
