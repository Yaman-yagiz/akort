#!/bin/sh
# TensorRT-LLM 1.2.1 environment: NVIDIA's pip install path (the prebuilt image is
# ~21 GB compressed; it cannot be pulled on this disk). Installed into a volume named
# /venv inside nvidia/cuda:13.0.3-runtime-ubuntu24.04; the server runs from the same volume.
set -eu
if [ -x /venv/bin/trtllm-serve ]; then
  echo "environment ready"
  exit 0
fi
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq
apt-get install -y -qq --no-install-recommends python3.12-venv python3-dev libopenmpi-dev openmpi-bin git >/dev/null
python3 -m venv /venv
/venv/bin/pip install -q --no-cache-dir --upgrade pip setuptools wheel
/venv/bin/pip install -q --no-cache-dir torch==2.9.1 torchvision --index-url https://download.pytorch.org/whl/cu130
/venv/bin/pip install -q --no-cache-dir --extra-index-url https://pypi.nvidia.com tensorrt_llm==1.2.1
# tensorrt_llm replaces torch with PyPI's CUDA 12.8 build; torchvision stays on CUDA 13.
/venv/bin/pip install -q --no-cache-dir --force-reinstall torch==2.9.1 torchvision==0.24.1   --index-url https://download.pytorch.org/whl/cu130
# FlashInfer kernels are compiled at run time.
apt-get install -y -qq --no-install-recommends cuda-nvcc-13-0 cuda-cudart-dev-13-0 cuda-cccl-13-0   libcublas-dev-13-0 libcurand-dev-13-0 libcusparse-dev-13-0 libcusolver-dev-13-0   cuda-nvrtc-dev-13-0 cuda-driver-dev-13-0 cuda-profiler-api-13-0 >/dev/null
/venv/bin/python -c "import tensorrt_llm; print('tensorrt_llm', tensorrt_llm.__version__)"
