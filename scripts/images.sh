#!/usr/bin/env bash
#
# Akort images: pull this version's prebuilt images, or build them here.
#
#   scripts/images.sh services        akort/api:1 (API and workers) and akort/web:1
#   scripts/images.sh jobs            training, export and inference images
#                                     (nvidia and spark; other profiles run no job containers)
#   scripts/images.sh --list [group]  image names: services, jobs or all (what a release publishes)
#   scripts/images.sh --tag           registry tag this checkout pulls; empty: built here
#   scripts/images.sh --channel       tag the code runs every image under (akort/<name>:1)
#
# Releases publish the images to the GitHub Container Registry
# (.github/workflows/release.yml):
#
#   ghcr.io/yaman-yagiz/akort-<name>:sha-<commit>     also :<version> and :<channel>
#
# This script pulls the images of the checked-out commit and tags them with the local
# names the code runs (akort/<name>:1). The allowlist, the image labels (commit, engine
# cache) and the reproducibility records then work as for a local build. The platform
# itself still never pulls: workers start only images that are already on the machine.
#
# Images are built here instead, with the Makefile targets as before, when:
#   - building is asked for: ./run.sh --build or AKORT_BUILD_IMAGES=1 (air-gapped installs);
#   - the checkout has local changes or no git history: prebuilt images would not match;
#   - the commit has no published images (between releases) or the registry is unreachable;
#   - one image is missing (its release build failed): only that image's family is built.
#
# Settings, from the environment first, then .env:
#   AKORT_BUILD_IMAGES=1       never pull; build every image here
#   AKORT_IMAGE_REGISTRY=...   registry and name prefix, e.g. an organisation mirror
#                              (default ghcr.io/yaman-yagiz/akort)
#   AKORT_IMAGE_TAG=...        pull this tag instead of the checkout's, e.g. 1.0.1
#   TRAINING_BASE=ngc          (environment only, as for make) CUDA images on the NGC base;
#                              x86_64 has no prebuilt NGC variant, so they are built here

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ENV_FILE="${AKORT_ENV_FILE:-$ROOT/.env}"
cd "$ROOT"

# Every image runs under this tag; a release also publishes it as the major channel.
CHANNEL=1
DEFAULT_REGISTRY=ghcr.io/yaman-yagiz/akort
SERVICES="api web"
# What `make build-training-all build-export build-inference-llamacpp` builds; the
# first one is small and doubles as a reachability probe. Not published, built on
# request only: the Unsloth images (AGPL-3.0 files; an install opts in with
# `make build-training-unsloth`) and TensorRT-LLM (25-60 GB, more than a CI runner's
# disk; `make build-inference-trtllm`).
JOBS="training-tabular-classification export-hf-hub training-llm-sft-lora
training-text-classification training-embedding training-evaluation export-merge
training-asr training-audio-classification training-llm-orpo-lora
training-llm-continued-pretrain training-token-classification
training-cross-encoder-rerank training-vision-classification export-gguf rag-index
export-vllm-check inference-vllm inference-llamacpp"

if [[ -t 1 ]]; then
  GREEN=$'\033[32m'; YELLOW=$'\033[33m'; RESET=$'\033[0m'
else
  GREEN=''; YELLOW=''; RESET=''
fi
info() { printf '    %s\n' "$*"; }
ok()   { printf '    %s✓%s %s\n' "$GREEN" "$RESET" "$*"; }
warn() { printf '    %s!%s %s\n' "$YELLOW" "$RESET" "$*"; }

# The environment wins over .env (last definition; quotes removed), as in compose.sh.
setting() {
  local name="$1" line=""
  if [[ -n "${!name:-}" ]]; then
    printf '%s' "${!name}"
    return 0
  fi
  if [[ -f "$ENV_FILE" ]]; then
    line="$(grep -E "^$name=" "$ENV_FILE" | tail -n 1 || true)"
  fi
  line="${line#*=}"
  line="${line%\"}"; line="${line#\"}"
  printf '%s' "$line"
}

registry() {
  local value
  value="$(setting AKORT_IMAGE_REGISTRY)"
  printf '%s' "${value:-$DEFAULT_REGISTRY}"
}

# Sets TAG, the registry tag to pull. Empty when the images are built here; WHY says why.
choose_tag() {
  TAG=""
  WHY=""
  if [[ "$(setting AKORT_BUILD_IMAGES)" == 1 ]]; then
    WHY="building was asked for (--build or AKORT_BUILD_IMAGES=1)"
    return 0
  fi
  TAG="$(setting AKORT_IMAGE_TAG)"
  [[ -z "$TAG" ]] || return 0
  local revision
  revision="$(./scripts/git_revision.sh)"
  case "$revision" in
    unknown) WHY="this copy has no git history, so its version is unknown" ;;
    *-dirty) WHY="the checkout has local changes that prebuilt images would not contain" ;;
    *) TAG="sha-$revision" ;;
  esac
}

# A checkout between releases: say which release has prebuilt images.
release_hint() {
  local latest
  git describe --tags --exact-match HEAD >/dev/null 2>&1 && return 0
  latest="$(git describe --tags --abbrev=0 --match 'v[0-9]*' 2>/dev/null || true)"
  if [[ -n "$latest" ]]; then
    info "Prebuilt images are published for releases; for the latest: git checkout $latest"
  fi
}

# Pulls <registry>-<name>:<tag> and tags it akort/<name>:<channel>. Older pulls of the
# same image are untagged, so `docker image prune` frees them after an upgrade.
PULL_ERROR=""
pull() {
  local name="$1" remote old
  remote="$(registry)-$name:$TAG"
  if ! PULL_ERROR="$(docker pull --quiet "$remote" 2>&1 >/dev/null)"; then
    PULL_ERROR="$(printf '%s\n' "$PULL_ERROR" | head -n 1)"
    PULL_ERROR="${PULL_ERROR#Error response from daemon: }"
    return 1
  fi
  docker tag "$remote" "akort/$name:$CHANNEL" || return 1
  for old in $(docker images --format '{{.Repository}}:{{.Tag}}' "$(registry)-$name" 2>/dev/null || true); do
    [[ "$old" == "$remote" ]] || docker rmi "$old" >/dev/null 2>&1 || true
  done
}

get_services() {
  local enabled
  choose_tag
  if [[ -n "$TAG" ]]; then
    info "Pulling $(registry)-{api,web}:$TAG"
    if pull api && pull web; then
      ok "akort/api:$CHANNEL and akort/web:$CHANNEL (prebuilt)"
      # MLflow is optional and only two pip packages on the official image: built here.
      # (Captured first: `grep -q` closing the pipe early would fail it under pipefail.)
      enabled="$(./scripts/compose.sh config --services 2>/dev/null || true)"
      if grep -qx mlflow <<<"$enabled"; then
        ./scripts/compose.sh build mlflow
      fi
      return 0
    fi
    warn "Could not pull the prebuilt images ($PULL_ERROR): this commit has no published"
    warn "images, or the registry cannot be reached."
    release_hint
    WHY="they could not be pulled"
  fi
  info "Building the API and web images here: $WHY."
  ./scripts/compose.sh build
}

# Base of the CUDA training images (Makefile TRAINING_BASE). Empty: the Makefile's
# default for the machine. RTX 50xx and other Blackwell cards (compute capability 10+)
# need the NGC base on x86_64 too.
training_base() {
  if [[ -n "${TRAINING_BASE:-}" ]]; then
    printf '%s' "$TRAINING_BASE"
    return 0
  fi
  [[ "$(uname -m)" == x86_64 ]] && command -v nvidia-smi >/dev/null 2>&1 || return 0
  local major
  major="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null \
    | cut -d. -f1 | sort -n | tail -n 1 || true)"
  case "$major" in
    '' | *[!0-9]*) return 0 ;;
  esac
  if [[ "$major" -ge 10 ]]; then printf ngc; fi
}

# Makefile targets that build the given job images. The CUDA images start from
# akort/training-base:1, which pulled images do not leave behind: its target comes first.
build_targets() {
  local name
  for name in "$@"; do
    case "$name" in
      training-llm-sft-lora | training-text-classification | training-embedding \
        | training-evaluation | export-merge)
        echo build-training-base build-training ;;
      training-asr | training-audio-classification)
        echo build-training-base build-training-audio ;;
      training-llm-orpo-lora | training-llm-continued-pretrain)
        echo build-training-base build-training-preference ;;
      training-token-classification | training-cross-encoder-rerank)
        echo build-training-base build-training-encoder ;;
      training-vision-classification) echo build-training-base build-training-vision ;;
      training-tabular-classification) echo build-training-tabular ;;
      export-gguf | export-hf-hub | export-vllm-check | inference-vllm | rag-index)
        echo build-export ;;
      inference-llamacpp) echo build-inference-llamacpp ;;
      *)
        echo "No build target for '$name'" >&2
        exit 2
        ;;
    esac
  done | tr ' ' '\n' | awk 'NF && !seen[$0]++' | tr '\n' ' '
}

get_jobs() {
  local profile base name failed="" pulled=0 targets
  profile="$(./scripts/compose.sh --print-profile)"
  case "$profile" in
    nvidia | spark) ;;
    *)
      info "The $profile profile runs no job containers; job images skipped."
      return 0
      ;;
  esac
  base="$(training_base)"
  choose_tag
  if [[ -n "$TAG" && "$base" == ngc && "$(uname -m)" == x86_64 ]]; then
    TAG=""
    WHY="the NGC base (TRAINING_BASE=ngc, RTX 50xx) has no prebuilt x86_64 images"
  fi
  if [[ -z "$TAG" ]]; then
    info "Building the job images here: $WHY."
    failed="$JOBS"
  else
    info "Pulling $(registry)-*:$TAG"
    info "A first install downloads about 20 GB (x86_64) or 26 GB (DGX Spark); an upgrade only what changed."
    for name in $JOBS; do
      if pull "$name"; then
        ok "akort/$name:$CHANNEL"
        pulled=$((pulled + 1))
      elif [[ $pulled -eq 0 ]]; then
        # Nothing came through: the registry is unreachable or this commit was not published.
        warn "Could not pull the prebuilt images ($PULL_ERROR): this commit has no published"
        warn "images, or the registry cannot be reached."
        release_hint
        failed="$JOBS"
        break
      else
        warn "Could not pull $name ($PULL_ERROR); it is built here."
        failed="$failed $name"
      fi
    done
  fi
  [[ -n "$failed" ]] || return 0
  # shellcheck disable=SC2086 # word splitting is intended
  targets="$(build_targets $failed)"
  targets="${targets% }"
  if ! command -v make >/dev/null 2>&1; then
    warn "Building needs make, which is not installed."
    return 1
  fi
  info "Building: make $targets${base:+ TRAINING_BASE=$base}"
  info "CUDA images take a while to build: from minutes to over an hour."
  # -k: one image that fails to build (llama.cpp without nvidia-smi) does not stop the others.
  # shellcheck disable=SC2086
  make -k --no-print-directory $targets ${base:+TRAINING_BASE=$base}
}

usage() {
  awk 'NR>1 && /^#/ {sub(/^# ?/, ""); print; next} NR>1 {exit}' "$ROOT/scripts/images.sh"
}

case "${1:-}" in
  --list)
    case "${2:-all}" in
      services) printf '%s\n' $SERVICES ;;
      jobs) printf '%s\n' $JOBS ;;
      all) printf '%s\n' $SERVICES $JOBS ;;
      *)
        echo "Unknown group: $2 (services, jobs or all)" >&2
        exit 2
        ;;
    esac
    exit 0
    ;;
  --tag)
    choose_tag
    printf '%s\n' "$TAG"
    exit 0
    ;;
  --channel)
    echo "$CHANNEL"
    exit 0
    ;;
  '' | -h | --help)
    usage
    exit 0
    ;;
esac

for group in "$@"; do
  case "$group" in
    services | jobs) ;;
    *)
      echo "Unknown argument: $group (help: scripts/images.sh --help)" >&2
      exit 2
      ;;
  esac
done
for group in "$@"; do
  case "$group" in
    services) get_services ;;
    jobs) get_jobs ;;
  esac
done
