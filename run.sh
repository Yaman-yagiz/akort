#!/usr/bin/env bash
#
# Akort: install, upgrade and start with one command.
#
#   ./run.sh              install, upgrade, start and wait until healthy
#   ./run.sh --spark      NVIDIA DGX Spark server (aarch64; opens to the LAN)
#   ./run.sh --nvidia     Linux workstation with an NVIDIA GPU (x86_64) [--gpu]
#   ./run.sh --mac        Apple Silicon (training runs on the host, MPS)
#   ./run.sh --demo       no GPU; mock provider (no real training)
#   ./run.sh --lan [--host name]  open to the LAN (web + S3 API); --local: this machine only
#   ./run.sh --tls | --no-tls     turn HTTPS on / off (on by default for a LAN install)
#   ./run.sh --build      build the images here instead of pulling the prebuilt ones
#   ./run.sh --dev        hot-reload development mode (runs in the foreground)
#   ./run.sh --fresh      delete the volumes and install from scratch (DATA LOSS)
#   ./run.sh --no-seed    do not create demo data
#   ./run.sh --stop       stop the services
#   ./run.sh --status     print a status summary
#
# The profile is chosen once and written to .env (AKORT_PROFILE); later runs,
# `make` targets and backup/restore use the same profile (scripts/compose.sh).
# Without a profile flag it is detected from the machine. Details:
# docs/install.md.
#
# Images: a release publishes every image; this script pulls the ones of the
# checked-out commit and builds what it cannot pull (scripts/images.sh). Air-gapped
# installs: --build, or AKORT_BUILD_IMAGES=1 in .env.
#
# The script is idempotent: running it again upgrades the install without
# breaking it. No step is skipped silently; every step is printed.

set -Eeuo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")"

# --- Output -----------------------------------------------------------------

if [[ -t 1 ]]; then
  BOLD=$'\033[1m'; DIM=$'\033[2m'; RED=$'\033[31m'; GREEN=$'\033[32m'
  YELLOW=$'\033[33m'; BLUE=$'\033[34m'; RESET=$'\033[0m'
else
  BOLD=''; DIM=''; RED=''; GREEN=''; YELLOW=''; BLUE=''; RESET=''
fi

step()  { printf '\n%s==>%s %s%s%s\n' "$BLUE" "$RESET" "$BOLD" "$*" "$RESET"; }
info()  { printf '    %s\n' "$*"; }
ok()    { printf '    %s✓%s %s\n' "$GREEN" "$RESET" "$*"; }
warn()  { printf '    %s!%s %s\n' "$YELLOW" "$RESET" "$*"; }
fail()  { printf '\n%sERROR:%s %s\n\n' "$RED" "$RESET" "$*" >&2; exit 1; }

trap 'fail "Unexpected error (line $LINENO). See the output above."' ERR

# --- Options ----------------------------------------------------------------

MODE="up"; REQUESTED_PROFILE=""; EXPOSURE_ARGS=(); TLS_ARGS=(); DEV=0; SEED=1; FRESH=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --spark)          REQUESTED_PROFILE="spark" ;;
    --nvidia|--gpu)   REQUESTED_PROFILE="nvidia" ;;
    --mac)            REQUESTED_PROFILE="mac" ;;
    --demo)           REQUESTED_PROFILE="demo" ;;
    --lan)            EXPOSURE_ARGS=(--lan) ;;
    --local)          EXPOSURE_ARGS=(--local) ;;
    --host)           EXPOSURE_ARGS=(--host "${2:-}"); shift ;;
    --tls)            TLS_ARGS=(--tls) ;;
    --no-tls)         TLS_ARGS=(--no-tls) ;;
    --build)          export AKORT_BUILD_IMAGES=1 ;;
    --dev)            DEV=1 ;;
    --fresh)          FRESH=1 ;;
    --no-seed)        SEED=0 ;;
    --stop)           MODE="stop" ;;
    --status)         MODE="status" ;;
    -h|--help) awk 'NR>1 && /^#/ {sub(/^# ?/, ""); print; next} NR>1 {exit}' "$0"; exit 0 ;;
    *)         fail "Unknown option: $1  (help: ./run.sh --help)" ;;
  esac
  shift
done

# The profile picks the layers (gpu, spark, hostworker, datadir...): single source
# scripts/compose.sh. `make` targets and backup/restore use it too.
dc() { AKORT_DEV="$DEV" ./scripts/compose.sh "$@"; }

# --- Prerequisites ----------------------------------------------------------

require_prerequisites() {
  step "Checking prerequisites"

  command -v docker >/dev/null 2>&1 || fail \
    "Docker not found. Install it: https://docs.docker.com/get-docker/"

  docker compose version >/dev/null 2>&1 || fail \
    "'docker compose' not found. Docker Compose v2 is required (the old 'docker-compose' is not supported)."

  docker info >/dev/null 2>&1 || fail \
    "Docker is not running. Start Docker Desktop, or the service with 'systemctl start docker'."

  ok "docker $(docker version --format '{{.Server.Version}}' 2>/dev/null || echo '?')"

  if ! command -v openssl >/dev/null 2>&1; then
    warn "openssl not found; /dev/urandom will be used to generate SECRET_KEY."
  fi

  if [[ "$PROFILE" == "nvidia" || "$PROFILE" == "spark" ]]; then
    # The GPU is taken by `--gpus` and by compose's device request; both work through
    # the NVIDIA Container Toolkit's OCI hook. Docker does not also need an `nvidia`
    # runtime registration: DGX OS 7.4 (Spark) installs the toolkit unregistered and the
    # GPU is visible in the container (2026-10-14). Registration or the hook is enough.
    if docker info --format '{{json .Runtimes}}' 2>/dev/null | grep -q nvidia; then
      ok "NVIDIA container runtime ready"
    elif command -v nvidia-container-runtime-hook >/dev/null 2>&1; then
      ok "NVIDIA Container Toolkit ready (--gpus hook)"
    else
      fail "The '${PROFILE}' profile needs the NVIDIA Container Toolkit; it was not found.
    Arch Linux:     sudo pacman -S nvidia-container-toolkit
    Ubuntu/DGX OS:  sudo apt install nvidia-container-toolkit
    Then:           sudo nvidia-ctk runtime configure --runtime=docker && sudo systemctl restart docker
    Check:          docker run --rm --gpus all ubuntu:24.04 nvidia-smi"
    fi
  fi
  if [[ "$PROFILE" == "spark" && "$(uname -m)" != "aarch64" ]]; then
    fail "The spark profile is for aarch64 (NVIDIA DGX Spark); this machine: $(uname -m)."
  fi

  # On macOS Docker runs in a separate Linux VM: there is NO GPU passthrough.
  if [[ "$(uname -s)" == "Darwin" && "$PROFILE" != "mac" && "$PROFILE" != "demo" ]]; then
    fail "The '$PROFILE' profile does not run on macOS; choose --mac (training on the host) or --demo."
  fi
}

# --- .env -------------------------------------------------------------------

# Can the requested profile run on this machine: checked BEFORE writing to .env.
check_requested_profile() {
  case "$REQUESTED_PROFILE" in
    spark)
      [[ "$(uname -s)" == Linux && "$(uname -m)" == aarch64 ]] \
        || fail "The spark profile is for NVIDIA DGX Spark (Linux aarch64); this machine: $(uname -s) $(uname -m)."
      ;;
    nvidia)
      [[ "$(uname -s)" == Linux ]] \
        || fail "The nvidia profile is for Linux with an NVIDIA GPU; on macOS choose --mac or --demo."
      ;;
    mac)
      [[ "$(uname -s)" == Darwin && "$(uname -m)" == arm64 ]] \
        || fail "The mac profile is for Apple Silicon (macOS arm64)."
      ;;
  esac
}

ensure_env() {
  step "Preparing .env"
  check_requested_profile
  local args=() output line
  [[ -n "$REQUESTED_PROFILE" ]] && args+=(--profile "$REQUESTED_PROFILE")
  args+=(${EXPOSURE_ARGS[@]+"${EXPOSURE_ARGS[@]}"} ${TLS_ARGS[@]+"${TLS_ARGS[@]}"})
  # Process substitution would swallow the exit code: output is captured first, so an error stops.
  output="$(./scripts/init_env.sh ${args[@]+"${args[@]}"} 2>&1)" || fail "$output"
  while IFS= read -r line; do [[ -n "$line" ]] && info "$line"; done <<<"$output"
  PROFILE="$(./scripts/compose.sh --print-profile)"
  local layers="base" file
  for file in $(./scripts/compose.sh --print-files); do
    [[ "$file" == -f ]] && continue
    file="$(basename -- "$file" .yml)"
    file="${file#docker-compose}"
    [[ -n "${file#.}" ]] && layers="$layers + ${file#.}"
  done
  ok "Profile: $PROFILE (layers: $layers)"
}

# If the same key is defined twice, the LAST one wins (like compose and pydantic).
env_value() { grep -E "^$1=" .env | tail -n 1 | cut -d= -f2- || true; }

tls_dir() {
  local dir; dir="$(env_value AKORT_TLS_DIR)"
  printf '%s' "${dir:-volumes/tls}"
}

# URL: the scheme's default port (80/443) is not written.
web_url() {
  local host; host="$(env_value AKORT_PUBLIC_HOST)"; host="${host:-localhost}"
  local port
  if [[ "$(env_value AKORT_TLS)" == 1 ]]; then
    port="$(env_value WEB_TLS_PORT)"; port="${port:-443}"
    [[ "$port" == 443 ]] && printf 'https://%s' "$host" || printf 'https://%s:%s' "$host" "$port"
  else
    port="$(env_value WEB_PORT)"; port="${port:-8080}"
    printf 'http://%s:%s' "$host" "$port"
  fi
}

# With TLS on, the certificate is checked on every start: renewed if missing, if it
# does not cover the name or if it has less than 30 days left (in-house CA). The
# organisation's own certificate is never touched; a problem only gives a warning.
ensure_certs() {
  [[ "$(env_value AKORT_TLS)" == 1 ]] || return 0
  step "Checking the TLS certificate"
  local output line
  if output="$(./scripts/make_certs.sh 2>&1)"; then
    while IFS= read -r line; do [[ -n "$line" ]] && info "$line"; done <<<"$output"
  else
    while IFS= read -r line; do [[ -n "$line" ]] && warn "$line"; done <<<"$output"
    [[ -s "$(tls_dir)/server/server.crt" && -s "$(tls_dir)/server/server.key" ]] \
      || fail "TLS is on but there is no certificate: make certs"
  fi
}

# --- Services ---------------------------------------------------------------

start_services() {
  if [[ $FRESH -eq 1 ]]; then
    step "Deleting the existing install (--fresh)"
    warn "Every volume will be deleted: the database, MinIO objects, MLflow records."
    printf '    Continue? [y/N] '
    read -r answer
    [[ "$answer" =~ ^[eEyY]$ ]] || fail "Cancelled."
    dc --profile monitoring down -v
    ok "Volumes deleted"
  fi

  # If a worker restarts, the running job container is stopped (SIGTERM, cancel
  # checkpoint) and the job is closed: no orphan container is left
  # (backend/app/workers/supervision.py). The user is asked first.
  local running
  running="$(docker ps --filter label=akort.run_id --format '{{.Names}}' 2>/dev/null || true)"
  if [[ -n "$running" ]]; then
    warn "Jobs are running: $(tr '\n' ' ' <<<"$running")"
    warn "Restarting the workers stops these jobs; a training run can be resumed from its last checkpoint."
    if [[ -t 0 ]]; then
      printf '    Continue? [y/N] '
      read -r answer
      [[ "$answer" =~ ^[eEyY]$ ]] || fail "Cancelled; run again when the jobs are done."
    fi
  fi

  step "Getting the API and web images"
  ./scripts/images.sh services || fail "Could not get the API and web images (see above)."

  step "Starting services"
  dc up -d
  ok "Containers are up"
}

# Training, export and inference images (nvidia and spark). After the services: the web
# interface is already usable while they download or build.
get_job_images() {
  [[ "$PROFILE" == nvidia || "$PROFILE" == spark ]] || return 0
  step "Getting the job images (training, export, inference)"
  info "The web interface is already up: $(web_url)"
  if ./scripts/images.sh jobs; then
    ok "Job images ready"
  else
    warn "Some job images are missing; jobs that need them fail until they exist."
    warn "Try again with ./run.sh, or build by hand: make build-training-all build-export"
  fi
}

wait_for_health() {
  step "Waiting for the services to become healthy"

  local api_port; api_port="$(env_value API_PORT)"; api_port="${api_port:-8000}"
  local deadline=$((SECONDS + 240)) body="" code="000" reply="" down=0

  while (( SECONDS < deadline )); do
    # NO `-f`: on 503 the body says which dependency is not ready.
    # `curl -f` used to drop the body and print "Son yanit: <bos>" (GitHub #1).
    reply="$(curl -sS --max-time 5 -w '\n%{http_code}' \
      "http://localhost:${api_port}/health/ready" 2>/dev/null || true)"
    code="${reply##*$'\n'}"; body="${reply%$'\n'*}"
    [[ "$code" =~ ^[0-9]{3}$ ]] || { code="000"; body=""; }
    if [[ "$code" == 200 ]] && grep -q '"status":"ready"' <<<"$body"; then
      ok "API ready"
      # Print each subsystem's readiness one by one: if it is not "ready",
      # nobody has to hunt for the one that failed.
      python3 - "$body" <<'PY' 2>/dev/null || true
import json, sys
for name, healthy in (json.loads(sys.argv[1]).get("checks") or {}).items():
    print(f"    {'✓' if healthy else '✗'} {name}")
PY
      return 0
    fi
    # If the API container is not running (exited, restarting), waiting 240 s is
    # pointless: after ~15 s in a row without it, go straight to diagnosis.
    if [[ -z "$(dc ps -q --status running api 2>/dev/null || true)" ]]; then
      down=$((down + 1))
      (( down < 5 )) || break
    else
      down=0
    fi
    sleep 3
  done

  if (( down >= 5 )); then
    warn "The API container is not running (it exited or keeps restarting)."
  else
    warn "The API was not ready within 240 seconds."
  fi
  local line svc
  while IFS= read -r line; do
    warn "$line"
  done < <(python3 scripts/readiness_report.py "$code" "$body" .env 2>/dev/null \
    || printf 'Last response: HTTP %s %s\n' "$code" "${body:-<empty>}")
  for svc in $(python3 scripts/readiness_report.py --services "$code" "$body" .env 2>/dev/null \
    || echo api); do
    info "--- ${svc}: status and last logs"
    { dc ps "$svc" 2>&1 || true; } | sed 's/^/    /'
    { dc logs --no-color --tail=20 "$svc" 2>&1 || true; } | sed 's/^/    /'
  done
  info "More:  ./scripts/compose.sh logs --tail=200 <service>"
  fail "Could not confirm that the install started."
}

# Web (nginx) from the address the browser sees; with TLS, verified with the in-house CA.
wait_for_web() {
  local url curl_args=(-fsS --max-time 5) ca deadline=$((SECONDS + 60))
  if [[ "$(env_value AKORT_TLS)" == 1 ]]; then
    local port; port="$(env_value WEB_TLS_PORT)"; port="${port:-443}"
    url="https://localhost:${port}/nginx-health"
    ca="$(tls_dir)/ca/ca.crt"
    # The organisation's own certificate may not cover localhost: only access is checked.
    if [[ -s "$ca" ]] && openssl verify -CAfile "$ca" "$(tls_dir)/server/server.crt" >/dev/null 2>&1; then
      curl_args+=(--cacert "$ca")
    else
      curl_args+=(-k)
    fi
  else
    local port; port="$(env_value WEB_PORT)"; port="${port:-8080}"
    url="http://localhost:${port}/nginx-health"
  fi
  while (( SECONDS < deadline )); do
    if curl "${curl_args[@]}" "$url" >/dev/null 2>&1; then
      ok "Web: $(web_url)"
      return 0
    fi
    sleep 2
  done
  warn "The web server did not answer at ${url}."
  info "Logs:  ./scripts/compose.sh logs --tail=60 web"
  fail "Could not confirm that the install started."
}

run_migrations() {
  step "Upgrading the database schema"
  # The schema changes ONLY through Alembic (there is no create_all).
  dc exec -T api alembic upgrade head >/dev/null
  ok "Alembic: $(dc exec -T api alembic current 2>/dev/null | tail -1)"
}

run_seed() {
  if [[ $SEED -eq 0 ]]; then
    step "Seed skipped (--no-seed)"
    return 0
  fi
  step "Creating demo data"
  info "Idempotent: existing records are not changed."
  dc exec -T api python -m app.cli seed >/dev/null
  ok "Seed done"
}

sync_templates() {
  step "Syncing training templates"
  dc exec -T api python -m app.cli sync-templates >/dev/null 2>&1 \
    && ok "Templates up to date" \
    || warn "sync-templates could not run (skipped)"
}

print_summary() {
  local api minio mlflow grafana host lan
  api="$(env_value API_PORT)";       api="${api:-8000}"
  minio="$(env_value MINIO_CONSOLE_PORT)"; minio="${minio:-9001}"
  mlflow="$(env_value MLFLOW_PORT)"; mlflow="${mlflow:-5000}"
  grafana="$(env_value GRAFANA_PORT)"; grafana="${grafana:-3000}"
  host="$(env_value AKORT_PUBLIC_HOST)"; host="${host:-localhost}"
  lan="$(env_value AKORT_LAN_BIND)"

  printf '\n%s%s Akort is ready %s (profile: %s)\n\n' "$BOLD" "$GREEN" "$RESET" "$PROFILE"
  printf '  %-10s %s\n' "Web"  "$(web_url)"
  printf '  %-10s %s %s(this machine only)%s\n' "API" "http://localhost:${api}/api/docs" "$DIM" "$RESET"
  printf '  %-10s %s %s(this machine only)%s\n' "MinIO" "http://localhost:${minio}" "$DIM" "$RESET"
  if [[ -n "$(env_value MLFLOW_TRACKING_URI)" ]]; then
    printf '  %-10s %s %s(this machine only)%s\n' "MLflow" "http://localhost:${mlflow}" "$DIM" "$RESET"
  fi
  printf '  %-10s %s%s (with --profile monitoring; this machine only)%s\n' \
         "Grafana" "http://localhost:${grafana}" "$DIM" "$RESET"
  if [[ "$(env_value AKORT_TLS)" == 1 && -s "$(tls_dir)/ca/ca.crt" ]]; then
    printf '  %-10s %s %s(add once to team computers: docs/install.md, "TLS")%s\n' \
      "CA" "$(tls_dir)/ca/ca.crt" "$DIM" "$RESET"
  fi
  if [[ -n "$lan" && "$lan" != "127.0.0.1" ]]; then
    printf '  %sFrom the LAN: web and S3 API. Local-only tools over an SSH tunnel:%s\n' "$DIM" "$RESET"
    printf '    ssh -L %s:127.0.0.1:%s -L %s:127.0.0.1:%s <user>@%s\n' \
      "$mlflow" "$mlflow" "$minio" "$minio" "$host"
  fi

  printf '\n  %sAdministrator:%s %s  %s(password: .env -> SEED_ADMIN_PASSWORD; change it after the first sign-in)%s\n' \
    "$BOLD" "$RESET" "$(env_value SEED_ADMIN_EMAIL)" "$DIM" "$RESET"
  if [[ "$(env_value SEED_DEMO_USERS)" == "true" ]]; then
    printf '  %sDemo accounts are on (local development only): researcher@example.com, viewer@example.com%s\n' \
      "$DIM" "$RESET"
  fi

  printf '\n  %-10s %s\n' "Provider" "$(env_value COMPUTE_PROVIDER)"
  if [[ "$PROFILE" == "mac" ]]; then
    printf '  %sTraining runs on the HOST; container workers were not started.%s\n' \
      "$DIM" "$RESET"
    printf '  %sRun these in two terminals:%s\n' "$BOLD" "$RESET"
    printf '    make worker-host q=gpu    %s# training%s\n' "$DIM" "$RESET"
    printf '    make worker-host q=cpu    %s# validation, export, RAG indexing%s\n' \
      "$DIM" "$RESET"
    if [[ ! -x training/.venv/bin/python ]]; then
      printf '  %sNo training environment yet: run "make setup-training-host" first.%s\n' "$YELLOW" "$RESET"
    fi
  fi
  if [[ "$PROFILE" == "demo" ]]; then
    printf '  %sDemo profile: events RECORDED from a real training run are replayed.%s\n' "$DIM" "$RESET"
    printf '  %sFor real training use --nvidia / --spark on a GPU machine, or --mac on a Mac.%s\n' "$DIM" "$RESET"
  fi
  if [[ "$PROFILE" == "nvidia" || "$PROFILE" == "spark" ]]; then
    printf '  %sOptional images: make build-training-unsloth (Unsloth), make build-inference-trtllm (TensorRT-LLM)%s\n' \
      "$DIM" "$RESET"
  fi

  printf '\n  %sEnter Hugging Face tokens in the web UI: Settings -> Credentials.%s\n' \
    "$DIM" "$RESET"
  printf '  %sTo stop: ./run.sh --stop%s\n\n' "$DIM" "$RESET"
}

# --- Modes ------------------------------------------------------------------

case "$MODE" in
  stop)
    step "Stopping services"
    dc --profile monitoring down
    ok "Stopped (data kept; to delete it: ./run.sh --fresh)"
    exit 0
    ;;
  status)
    dc ps
    exit 0
    ;;
esac

ensure_env
require_prerequisites
ensure_certs

if [[ "$DEV" == "1" ]]; then
  step "Development mode (hot reload)"
  info "Runs in the foreground; press Ctrl-C to stop."
  dc up --build
  exit 0
fi

start_services
wait_for_health
wait_for_web
run_migrations
run_seed
sync_templates
get_job_images
print_summary
