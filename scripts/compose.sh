#!/usr/bin/env bash
#
# Akort compose wrapper: picks the right layers for the install profile.
#
#   scripts/compose.sh up -d --build       docker compose ... up -d --build
#   scripts/compose.sh --print-files       prints only the -f arguments
#   scripts/compose.sh --print-profile     prints the active profile
#   scripts/compose.sh --detect-profile    prints the recommended profile for this machine
#
# The profile comes, in order, from the env var AKORT_PROFILE, AKORT_PROFILE in
# .env, or the machine itself (see docs/install.md):
#
#   spark   NVIDIA DGX Spark (aarch64, unified memory)    base + gpu + spark
#   nvidia  Linux + NVIDIA GPU (x86_64 workstation)       base + gpu
#   mac     Apple Silicon dev (training on host, MPS)     base + hostworker
#   demo    no GPU (mock provider; no real training)      base
#
# Layers are ADDED per profile, not picked by hand. Earlier `make up`, the runbook's
# update step and scripts/restore.sh used only the base file, so the memory guards
# on Spark and the data directories on a DATADIR install were silently dropped.
# All entry points (run.sh, Makefile, backup/restore) now call
# this script.
#
# Optional layers:
#   AKORT_TLS=1                        HTTPS (443) + S3 proxy (9443); make certs
#   AKORT_DATA_DIR=<absolute path>     data in host directories (added last)
#   AKORT_HOST_METRICS=1               Linux: host /proc and root dir read-only
#   AKORT_DEV=1                        development (hot reload; not persistent)
#   LOCAL_MODELS_DIR=<absolute path>   local models (HF folder, GGUF, upload)
#   OLLAMA_MODELS_DIR=<absolute path>  Ollama store (read-only)

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
INFRA="$ROOT/infra"
ENV_FILE="${AKORT_ENV_FILE:-$ROOT/.env}"
PROFILES="spark nvidia mac demo"

# Value of a key in .env (last definition; quotes removed). Empty if missing.
env_value() {
  [[ -f "$ENV_FILE" ]] || return 0
  local line
  line="$(grep -E "^$1=" "$ENV_FILE" | tail -n 1 || true)"
  line="${line#*=}"
  line="${line%\"}"; line="${line#\"}"
  line="${line%\'}"; line="${line#\'}"
  printf '%s' "$line"
}

# The environment variable wins over .env (for a one-off choice).
setting() {
  local name="$1"
  if [[ -n "${!name:-}" ]]; then printf '%s' "${!name}"; else env_value "$name"; fi
}

# `nvidia` runtime registration or the NVIDIA Container Toolkit hook: DGX OS
# 7.4 (Spark) installs the toolkit unregistered, `--gpus` works through the hook.
has_nvidia_runtime() {
  docker info --format '{{json .Runtimes}}' 2>/dev/null | grep -q nvidia \
    || command -v nvidia-container-runtime-hook >/dev/null 2>&1
}

detect_profile() {
  local os arch
  os="$(uname -s)"
  arch="$(uname -m)"
  if [[ "$os" == Darwin ]]; then
    # No MPS on Intel Macs: real training is not possible.
    [[ "$arch" == arm64 ]] && echo mac || echo demo
    return
  fi
  if [[ "$os" == Linux ]] && has_nvidia_runtime; then
    [[ "$arch" == aarch64 ]] && echo spark || echo nvidia
    return
  fi
  echo demo
}

active_profile() {
  local profile
  profile="$(setting AKORT_PROFILE)"
  [[ -n "$profile" ]] || profile="$(detect_profile)"
  case " $PROFILES " in
    *" $profile "*) printf '%s' "$profile" ;;
    *)
      echo "Unknown AKORT_PROFILE: '$profile'. Choices: $PROFILES" >&2
      exit 2
      ;;
  esac
}

compose_files() {
  local profile="$1"
  local files=(-f "$INFRA/docker-compose.yml")
  case "$profile" in
    spark) files+=(-f "$INFRA/docker-compose.gpu.yml" -f "$INFRA/docker-compose.spark.yml") ;;
    nvidia) files+=(-f "$INFRA/docker-compose.gpu.yml") ;;
    mac) files+=(-f "$INFRA/docker-compose.hostworker.yml") ;;
    demo) ;;
  esac
  if [[ "$(setting AKORT_HOST_METRICS)" == 1 ]]; then
    files+=(-f "$INFRA/docker-compose.hostmetrics.yml")
  fi
  if [[ "$(setting AKORT_TLS)" == 1 ]]; then
    files+=(-f "$INFRA/docker-compose.tls.yml")
  fi
  if [[ "${AKORT_DEV:-0}" == 1 ]]; then
    files+=(-f "$INFRA/docker-compose.dev.yml")
  fi
  # Local model directories: at the same path as on the host (GitHub #4).
  if [[ -n "$(setting LOCAL_MODELS_DIR)" ]]; then
    files+=(-f "$INFRA/docker-compose.localmodels.yml")
  fi
  if [[ -n "$(setting OLLAMA_MODELS_DIR)" ]]; then
    files+=(-f "$INFRA/docker-compose.ollama.yml")
  fi
  # The data dir layer goes LAST: it overrides the volume definitions of the other layers.
  if [[ -n "$(setting AKORT_DATA_DIR)" ]]; then
    files+=(-f "$INFRA/docker-compose.datadir.yml")
  fi
  printf '%s\n' "${files[@]}"
}

if [[ "${1:-}" == --detect-profile ]]; then
  detect_profile
  exit 0
fi

# An invalid profile stops here (inside a command substitution it would have
# silently continued with the base file).
PROFILE="$(active_profile)"

case "${1:-}" in
  --print-profile)
    echo "$PROFILE"
    exit 0
    ;;
  --print-files)
    compose_files "$PROFILE" | tr '\n' ' '
    echo
    exit 0
    ;;
esac

# Source commit of the built images (OCI revision label; the repro bundle reads
# the commit from the image because the container has no `.git`).
if [[ -z "${GIT_REVISION:-}" ]]; then
  GIT_REVISION="$("$ROOT/scripts/git_revision.sh")"
  export GIT_REVISION
fi

# Compatible with bash 3.2 on macOS: no `mapfile`, an empty array fails under `set -u`.
FILES=()
while IFS= read -r file; do FILES+=("$file"); done < <(compose_files "$PROFILE")
# Compose profiles: COMPOSE_PROFILES from `.env`/the environment and, if the platform's
# own MLflow service is configured, `mlflow` (ADR-0019; MLflow is optional).
# Passed as flags so they merge with `--profile` on the command line (the flag
# would override the COMPOSE_PROFILES variable).
profiles="$(setting COMPOSE_PROFILES)"
if [[ "$(setting MLFLOW_TRACKING_URI)" == http://mlflow:* ]]; then
  profiles="${profiles:+$profiles,}mlflow"
fi
OLD_IFS="$IFS"
IFS=','
for name in $profiles; do
  name="${name// /}"
  if [[ -n "$name" ]]; then FILES+=(--profile "$name"); fi
done
IFS="$OLD_IFS"
if [[ -f "$ENV_FILE" ]]; then
  exec docker compose --env-file "$ENV_FILE" "${FILES[@]}" "$@"
fi
exec docker compose "${FILES[@]}" "$@"
