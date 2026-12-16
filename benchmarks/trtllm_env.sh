#!/bin/sh
# TensorRT-LLM 1.2.1 ortami: NVIDIA'nin pip kurulum yolu (hazir imaj ~21 GB
# sikistirilmis; bu diskte cekilemez). nvidia/cuda:13.0.3-runtime-ubuntu24.04
# icinde /venv adli birime kurulur; sunucu ayni birimden calisir.
set -eu
if [ -x /venv/bin/trtllm-serve ]; then
  echo "ortam hazir"
  exit 0
fi
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq
apt-get install -y -qq --no-install-recommends python3.12-venv python3-dev libopenmpi-dev openmpi-bin git >/dev/null
python3 -m venv /venv
/venv/bin/pip install -q --no-cache-dir --upgrade pip setuptools wheel
/venv/bin/pip install -q --no-cache-dir torch==2.9.1 torchvision --index-url https://download.pytorch.org/whl/cu130
/venv/bin/pip install -q --no-cache-dir --extra-index-url https://pypi.nvidia.com tensorrt_llm==1.2.1
# tensorrt_llm torch'u PyPI'nin CUDA 12.8 yapisiyla degistirir; torchvision CUDA 13 kalir.
/venv/bin/pip install -q --no-cache-dir --force-reinstall torch==2.9.1 torchvision==0.24.1   --index-url https://download.pytorch.org/whl/cu130
# FlashInfer cekirdekleri calisirken derlenir.
apt-get install -y -qq --no-install-recommends cuda-nvcc-13-0 cuda-cudart-dev-13-0 cuda-cccl-13-0   libcublas-dev-13-0 libcurand-dev-13-0 libcusparse-dev-13-0 libcusolver-dev-13-0   cuda-nvrtc-dev-13-0 cuda-driver-dev-13-0 cuda-profiler-api-13-0 >/dev/null
/venv/bin/python -c "import tensorrt_llm; print('tensorrt_llm', tensorrt_llm.__version__)"
