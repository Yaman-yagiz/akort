#!/usr/bin/env bash
#
# Akort compose sarmalayicisi: kurulum profiline gore dogru katmanlari secer.
#
#   scripts/compose.sh up -d --build       docker compose ... up -d --build
#   scripts/compose.sh --print-files       yalnizca -f argumanlarini yazdirir
#   scripts/compose.sh --print-profile     etkin profili yazdirir
#   scripts/compose.sh --detect-profile    bu makine icin onerilen profili yazdirir
#
# Profil sirasiyla ortam degiskeni AKORT_PROFILE, .env'deki AKORT_PROFILE
# ya da makinenin kendisinden gelir (bkz. docs/install.md):
#
#   spark   NVIDIA DGX Spark (aarch64, birlesik bellek)   base + gpu + spark
#   nvidia  Linux + NVIDIA GPU (x86_64 is istasyonu)      base + gpu
#   mac     Apple Silicon gelistirme (egitim host'ta, MPS) base + hostworker
#   demo    GPU'suz (mock saglayici; gercek egitim yok)   base
#
# Katmanlar profile gore EKLENIR, elle secilmez. Eskiden `make up`, runbook'taki
# guncelleme adimi ve scripts/restore.sh yalnizca temel dosyayi kullaniyordu:
# Spark'ta bellek korumalari, DATADIR kurulumunda veri dizinleri sessizce
# dusuyordu. Butun giris noktalari (run.sh, Makefile, yedek/geri yukleme)
# artik bu betigi cagirir.
#
# Istege bagli katmanlar:
#   AKORT_TLS=1                   HTTPS (443) + S3 vekili (9443); make certs
#   AKORT_DATA_DIR=<mutlak yol>   veri host dizinlerinde (en sona eklenir)
#   AKORT_HOST_METRICS=1          Linux: host /proc ve kok dizini read-only
#   AKORT_DEV=1                   gelistirme (hot reload; kalici degil)
#   LOCAL_MODELS_DIR=<mutlak yol>   yerel modeller (HF klasoru, GGUF, yukleme)
#   OLLAMA_MODELS_DIR=<mutlak yol>  Ollama deposu (salt okunur)

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
INFRA="$ROOT/infra"
ENV_FILE="${AKORT_ENV_FILE:-$ROOT/.env}"
PROFILES="spark nvidia mac demo"

# .env'deki bir anahtarin degeri (son tanim; tirnaklar atilir). Yoksa bos.
env_value() {
  [[ -f "$ENV_FILE" ]] || return 0
  local line
  line="$(grep -E "^$1=" "$ENV_FILE" | tail -n 1 || true)"
  line="${line#*=}"
  line="${line%\"}"; line="${line#\"}"
  line="${line%\'}"; line="${line#\'}"
  printf '%s' "$line"
}

# Ortam degiskeni .env'den once gelir (tek seferlik secim icin).
setting() {
  local name="$1"
  if [[ -n "${!name:-}" ]]; then printf '%s' "${!name}"; else env_value "$name"; fi
}

# `nvidia` calisma zamani kaydi ya da NVIDIA Container Toolkit kancasi: DGX OS
# 7.4 (Spark) toolkit'i kayitsiz kurar, `--gpus` kancayla calisir.
has_nvidia_runtime() {
  docker info --format '{{json .Runtimes}}' 2>/dev/null | grep -q nvidia \
    || command -v nvidia-container-runtime-hook >/dev/null 2>&1
}

detect_profile() {
  local os arch
  os="$(uname -s)"
  arch="$(uname -m)"
  if [[ "$os" == Darwin ]]; then
    # Intel Mac'te MPS yok: gercek egitim yapilamaz.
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
  # Yerel model dizinleri: host'taki ayni yolla (GitHub #4).
  if [[ -n "$(setting LOCAL_MODELS_DIR)" ]]; then
    files+=(-f "$INFRA/docker-compose.localmodels.yml")
  fi
  if [[ -n "$(setting OLLAMA_MODELS_DIR)" ]]; then
    files+=(-f "$INFRA/docker-compose.ollama.yml")
  fi
  # Veri dizini katmani EN SONA: diger katmanlarin volume tanimlarini ezer.
  if [[ -n "$(setting AKORT_DATA_DIR)" ]]; then
    files+=(-f "$INFRA/docker-compose.datadir.yml")
  fi
  printf '%s\n' "${files[@]}"
}

if [[ "${1:-}" == --detect-profile ]]; then
  detect_profile
  exit 0
fi

# Gecersiz profil burada durdurur (komut ikamesi icinde kalsaydi sessizce
# temel dosyayla devam edilirdi).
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

# Derlenen imajlarin kaynak commit'i (OCI revision etiketi; repro paketi
# konteynerde `.git` olmadigi icin commit'i imajdan okur).
if [[ -z "${GIT_REVISION:-}" ]]; then
  GIT_REVISION="$("$ROOT/scripts/git_revision.sh")"
  export GIT_REVISION
fi

# macOS'taki bash 3.2 ile uyumlu: `mapfile` yok, bos dizi `set -u` ile patlar.
FILES=()
while IFS= read -r file; do FILES+=("$file"); done < <(compose_files "$PROFILE")
# Compose profilleri: `.env`/ortamdaki COMPOSE_PROFILES ve, platformun kendi
# MLflow servisi gosteriliyorsa, `mlflow` (ADR-0019; MLflow istege baglidir).
# Bayrak olarak verilir ki komut satirindaki `--profile` ile birlessin (bayrak
# COMPOSE_PROFILES degiskenini ezerdi).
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
