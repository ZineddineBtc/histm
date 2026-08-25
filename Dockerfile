# syntax=docker/dockerfile:1

# Two build targets:
#   --target cpu   small image, no GPU needed, uses the pure-PyTorch Mamba fallback
#   --target cuda  fused mamba-ssm CUDA kernels, requires an NVIDIA GPU at runtime

# ---------------------------------------------------------------------------
# CPU image
# ---------------------------------------------------------------------------
FROM python:3.11-slim AS cpu

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    JUPYTER_PORT=8888

RUN pip install --index-url https://download.pytorch.org/whl/cpu torch==2.5.1 \
    && pip install "jupyterlab>=4.3,<5" numpy pandas matplotlib tqdm

WORKDIR /workspace
COPY . /workspace
RUN pip install --no-deps -e .

EXPOSE 8888
CMD ["jupyter", "lab", "--ip=0.0.0.0", "--port=8888", "--no-browser", "--allow-root", \
     "--ServerApp.token=", "--ServerApp.password=", "--notebook-dir=/workspace"]

# ---------------------------------------------------------------------------
# CUDA image
# ---------------------------------------------------------------------------
FROM pytorch/pytorch:2.5.1-cuda12.1-cudnn9-runtime AS cuda

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    JUPYTER_PORT=8888

ARG CAUSAL_CONV1D_VERSION=1.5.0.post8
ARG MAMBA_SSM_VERSION=2.2.4
# mamba_ssm's __init__ imports MambaLMHeadModel, which needs generation output
# classes that transformers has since deleted, so transformers must stay old.
ARG TRANSFORMERS_VERSION=4.49.0
ARG EINOPS_VERSION=0.8.1

# Wheel tags are derived from the interpreter and the torch build in the base
# image, so bumping the base image tag does not silently install a mismatched
# binary. Upstream publishes no Windows wheels, which is the whole reason this
# image exists.
RUN set -eux; \
    PYTAG="cp$(python -c 'import sys; print(f"{sys.version_info.major}{sys.version_info.minor}")')"; \
    TORCH_MM="$(python -c 'import torch; print(".".join(torch.__version__.split(".")[:2]))')"; \
    ABI="$(python -c 'import torch; print("TRUE" if torch._C._GLIBCXX_USE_CXX11_ABI else "FALSE")')"; \
    CC_URL="https://github.com/Dao-AILab/causal-conv1d/releases/download/v${CAUSAL_CONV1D_VERSION}/causal_conv1d-${CAUSAL_CONV1D_VERSION}+cu12torch${TORCH_MM}cxx11abi${ABI}-${PYTAG}-${PYTAG}-linux_x86_64.whl"; \
    MS_URL="https://github.com/state-spaces/mamba/releases/download/v${MAMBA_SSM_VERSION}/mamba_ssm-${MAMBA_SSM_VERSION}+cu12torch${TORCH_MM}cxx11abi${ABI}-${PYTAG}-${PYTAG}-linux_x86_64.whl"; \
    echo "installing ${CC_URL}"; \
    echo "installing ${MS_URL}"; \
    pip install "${CC_URL}" "${MS_URL}" \
        "transformers==${TRANSFORMERS_VERSION}" "einops==${EINOPS_VERSION}"; \
    python -c "import mamba_ssm; print('mamba_ssm', mamba_ssm.__version__, 'imported')"

# JupyterLab below 4.3 crashes its extension manager against modern httpx.
RUN pip install "jupyterlab>=4.3,<5" numpy pandas matplotlib tqdm

WORKDIR /workspace
COPY . /workspace
RUN pip install --no-deps -e .

EXPOSE 8888
CMD ["jupyter", "lab", "--ip=0.0.0.0", "--port=8888", "--no-browser", "--allow-root", \
     "--ServerApp.token=", "--ServerApp.password=", "--notebook-dir=/workspace"]
