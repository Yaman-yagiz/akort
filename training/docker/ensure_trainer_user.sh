#!/bin/sh
# The training container's user: uid 1000 "trainer" (does not run as root).
#
# uid 1000 is required: the worker also runs as uid 1000 and both sides share
# the same job directory and HF cache; if ownership does not match, training
# cannot write to `output/`.
#
# Ubuntu 24.04 based images (NGC PyTorch/vLLM 25.x) reserve uid 1000 for the
# `ubuntu` user; `useradd --uid 1000` fails there with "UID 1000 is not unique"
# (the old `|| true` broke the `chown` that followed). The existing uid-1000
# user is removed and `trainer` is created. Idempotent.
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

# On some bases `python` exists only as `python3`; the provider's
# entry point runs `python -u ...`.
if ! command -v python >/dev/null 2>&1; then
    ln -s "$(command -v python3)" /usr/local/bin/python
fi

mkdir -p /workspace /app
chown -R trainer:trainer /workspace /app
echo "trainer: $(id trainer)"
