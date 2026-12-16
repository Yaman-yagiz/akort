#!/bin/sh
# Egitim konteynerinin kullanicisi: uid 1000 "trainer" (root olarak calismaz).
#
# uid 1000 sart: worker da uid 1000 ile calisir ve iki taraf ayni is dizinini
# ve HF onbellegini paylasir; sahiplik uyusmazsa egitim `output/`'a yazamaz.
#
# Ubuntu 24.04 tabanli imajlar (NGC PyTorch/vLLM 25.x) uid 1000'i `ubuntu`
# kullanicisina ayirir; `useradd --uid 1000` orada "UID 1000 is not unique"
# ile duser (eski `|| true` ise sonraki `chown`'u kiriyordu). Mevcut uid-1000
# kullanicisi kaldirilir, `trainer` yaratilir. Idempotenttir.
set -eu

existing="$(getent passwd 1000 | cut -d: -f1 || true)"
if [ -n "$existing" ] && [ "$existing" != "trainer" ]; then
    userdel --remove "$existing" 2>/dev/null || userdel "$existing"
fi

group="$(getent group 1000 | cut -d: -f1 || true)"
if [ -n "$group" ] && [ "$group" != "trainer" ]; then
    groupdel "$group" 2>/dev/null || true
fi

getent group trainer >/dev/null 2>&1 || groupadd --gid 1000 trainer 2>/dev/null || groupadd trainer
id -u trainer >/dev/null 2>&1 || useradd --create-home --uid 1000 --gid trainer trainer

# `python` adi bazi tabanlarda yalnizca `python3` olarak var; saglayicinin
# giris noktasi `python -u ...` calistirir.
if ! command -v python >/dev/null 2>&1; then
    ln -s "$(command -v python3)" /usr/local/bin/python
fi

mkdir -p /workspace /app
chown -R trainer:trainer /workspace /app
echo "trainer: $(id trainer)"
