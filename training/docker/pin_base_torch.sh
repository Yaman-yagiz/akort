#!/bin/sh
# Taban imajin getirdigi torch ailesini bir pip KISIT dosyasina yazar.
#
# Neden: torch/torchvision tabanin parcasidir (CUDA ile birlikte derlenmistir).
# Bir bagimlilik (or. `torchvision==X`, llama.cpp donusturucu gereksinimleri)
# pip'e torch'u "guncelletirse" CUDA'li torch sessizce PyPI'daki CPU ya da
# baska CUDA surumlu tekerlekle degisir (BUG-DEPLOY-13). aarch64'te (DGX
# Spark) PyPI'da uygun CUDA tekerlegi bile olmayabilir. Kisit dosyasi
# PIP_CONSTRAINT ile her `pip install`'a uygulanir; celiski varsa derleme
# ACIKCA duser.
set -eu

out="${1:-/app/constraints-base.txt}"
# Bazi tabanlarda (vllm-openai) `pip` betigi yoktur; modul her zaman vardir.
python3 -m pip list --format=freeze 2>/dev/null \
    | grep -iE '^(torch|torchvision|torchaudio|triton|pytorch-triton)==' > "$out" || true

if ! grep -qi '^torch==' "$out"; then
    echo "HATA: taban imajda torch bulunamadi; bu Dockerfile PyTorch tabani ister." >&2
    exit 1
fi
echo "Tabandan korunan paketler ($out):"
cat "$out"
