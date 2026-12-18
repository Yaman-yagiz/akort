#!/bin/sh
# Writes the torch family shipped by the base image to a pip CONSTRAINTS file.
#
# Why: torch/torchvision are part of the base (built together with CUDA).
# If a dependency (e.g. `torchvision==X`, the llama.cpp converter requirements)
# makes pip "upgrade" torch, the CUDA torch is silently replaced by a CPU wheel
# or a wheel for another CUDA version from PyPI (BUG-DEPLOY-13). On aarch64
# (DGX Spark) PyPI may not even have a suitable CUDA wheel. The constraints
# file is applied to every `pip install` through PIP_CONSTRAINT; on a conflict
# the build fails LOUDLY.
set -eu

out="${1:-/app/constraints-base.txt}"
# Some bases (vllm-openai) have no `pip` script; the module is always there.
python3 -m pip list --format=freeze 2>/dev/null \
    | grep -iE '^(torch|torchvision|torchaudio|triton|pytorch-triton)==' > "$out" || true

if ! grep -qi '^torch==' "$out"; then
    echo "ERROR: torch not found in the base image; this Dockerfile needs a PyTorch base." >&2
    exit 1
fi
echo "Packages kept from the base ($out):"
cat "$out"
