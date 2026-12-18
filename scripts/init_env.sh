#!/usr/bin/env bash
#
# Prepares .env for the install profile (called by make env and ./run.sh).
#
#   scripts/init_env.sh                       profile is detected from the machine
#   scripts/init_env.sh --profile spark       choose the profile explicitly (spark|nvidia|mac|demo)
#   scripts/init_env.sh --lan [--host name]   office LAN access (web + S3 API); ENVIRONMENT=prod
#   scripts/init_env.sh --local               this machine only
#   scripts/init_env.sh --tls | --no-tls      turn HTTPS (443) + S3 proxy (9443) on / off
#
# TLS: ON by default on a first install that is open to the network (in-house CA,
# scripts/make_certs.sh). Off on a local install; --tls turns it on.
#
# On a first install (no .env):
#   - SECRET_KEY, the Postgres/MinIO/Grafana passwords and the first admin password
#     are generated RANDOMLY; the admin password is printed once.
#   - The profile, compute provider and demo account setting are written per profile.
#   - The spark profile is taken as an office server: it is opened to the network by default.
# If .env exists: SECRETS ARE NOT TOUCHED (the database was set up with the current password).
# Only an explicitly requested profile/network setting is updated; a missing DOCKER_GID is added.

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ENV_FILE="${AKORT_ENV_FILE:-$ROOT/.env}"
EXAMPLE="$ROOT/.env.example"
# The default dir for local models is under volumes/ next to .env (absolute).
MODELS_DEFAULT="$(cd "$(dirname "$ENV_FILE")" && pwd)/volumes/models"

PROFILE=""
EXPOSURE=""   # lan | local | "" (no change)
HOST=""
TLS=""        # 1 | 0 | "" (no change; on a network-open first install = 1)

while [[ $# -gt 0 ]]; do
  case "$1" in
    --profile) PROFILE="${2:-}"; shift ;;
    --lan) EXPOSURE="lan" ;;
    --local) EXPOSURE="local" ;;
    --host) HOST="${2:-}"; EXPOSURE="lan"; shift ;;
    --tls) TLS=1 ;;
    --no-tls) TLS=0 ;;
    -h|--help) sed -n '2,21p' "$0"; exit 0 ;;
    *) echo "Unknown option: $1 (help: --help)" >&2; exit 2 ;;
  esac
  shift
done

case "$PROFILE" in
  ""|spark|nvidia|mac|demo) ;;
  *) echo "Unknown profile: '$PROFILE'. Choices: spark nvidia mac demo" >&2; exit 2 ;;
esac

random_secret() {
  if command -v openssl >/dev/null 2>&1; then
    openssl rand -hex "${1:-32}"
  else
    head -c "${1:-32}" /dev/urandom | od -An -tx1 | tr -d ' \n'
  fi
}

# Writes KEY=VALUE: changes the first definition in place, deletes later copies (the old
# `make env` APPENDED SECRET_KEY at the end; with two definitions the last one wins and
# changing the first had no effect). Appends at the end if there is no definition.
set_env() {
  python3 - "$ENV_FILE" "$1" "$2" <<'PY'
import re
import sys

path, key, value = sys.argv[1:4]
with open(path, encoding="utf-8") as handle:
    lines = handle.read().splitlines()
pattern = re.compile(rf"^{re.escape(key)}=")
result, written = [], False
for line in lines:
    if pattern.match(line):
        if not written:
            result.append(f"{key}={value}")
            written = True
        continue
    result.append(line)
if not written:
    result.append(f"{key}={value}")
with open(path, "w", encoding="utf-8") as handle:
    handle.write("\n".join(result) + "\n")
PY
}

get_env() {
  [[ -f "$ENV_FILE" ]] || return 0
  local line
  line="$(grep -E "^$1=" "$ENV_FILE" | tail -n 1 || true)"
  printf '%s' "${line#*=}"
}

default_host() {
  local name
  name="$(hostname -f 2>/dev/null || hostname 2>/dev/null || true)"
  if [[ -n "$name" && "$name" != localhost* ]]; then
    printf '%s' "$name"
    return
  fi
  # If the name cannot be resolved, the first non-local IPv4 address.
  if command -v ip >/dev/null 2>&1; then
    ip -4 -o addr show scope global 2>/dev/null | awk '{print $4}' | cut -d/ -f1 | head -n 1
  else
    ifconfig 2>/dev/null | awk '/inet / && $2 != "127.0.0.1" {print $2; exit}'
  fi
}

provider_for() {
  case "$1" in
    spark|nvidia) echo local-docker ;;
    mac) echo local-process ;;
    demo) echo mock ;;
  esac
}

# Port of the address: not written if it is the scheme's default (80/443).
with_port() {
  local scheme="$1" host="$2" port="$3"
  if [[ ( "$scheme" == https && "$port" == 443 ) || ( "$scheme" == http && "$port" == 80 ) ]]; then
    printf '%s://%s' "$scheme" "$host"
  else
    printf '%s://%s:%s' "$scheme" "$host" "$port"
  fi
}

apply_exposure() {
  local web_port minio_port tls web_tls_port s3_tls_port web_url s3_url
  web_port="$(get_env WEB_PORT)"; web_port="${web_port:-8080}"
  minio_port="$(get_env MINIO_PORT)"; minio_port="${minio_port:-9000}"
  tls="$(get_env AKORT_TLS)"
  web_tls_port="$(get_env WEB_TLS_PORT)"; web_tls_port="${web_tls_port:-443}"
  s3_tls_port="$(get_env S3_TLS_PORT)"; s3_tls_port="${s3_tls_port:-9443}"
  if [[ "$1" == lan ]]; then
    if [[ -z "$HOST" && "$(get_env AKORT_PUBLIC_HOST)" != localhost ]]; then
      HOST="$(get_env AKORT_PUBLIC_HOST)"
    fi
    [[ -n "$HOST" ]] || HOST="$(default_host)"
    [[ -n "$HOST" ]] || { echo "Could not find the server name; pass --host <name-or-ip>." >&2; exit 2; }
    set_env AKORT_LAN_BIND 0.0.0.0
    set_env SEED_DEMO_USERS false
    set_env ENVIRONMENT prod
  else
    HOST=localhost
    set_env AKORT_LAN_BIND 127.0.0.1
  fi
  set_env AKORT_PUBLIC_HOST "$HOST"
  if [[ "$tls" == 1 ]]; then
    # The browser reaches S3 through the HTTPS proxy in the web container; MinIO's
    # plain HTTP port stays open only to this machine (host worker, backup).
    web_url="$(with_port https "$HOST" "$web_tls_port")"
    s3_url="$(with_port https "$HOST" "$s3_tls_port")"
    set_env AKORT_S3_BIND 127.0.0.1
  else
    web_url="$(with_port http "$HOST" "$web_port")"
    s3_url="$(with_port http "$HOST" "$minio_port")"
    [[ "$1" == lan ]] && set_env AKORT_S3_BIND 0.0.0.0 || set_env AKORT_S3_BIND 127.0.0.1
  fi
  # The browser downloads/uploads files directly from/to S3 with signed URLs.
  set_env S3_PUBLIC_ENDPOINT "$s3_url"
  if [[ "$1" == lan ]]; then
    set_env CORS_ORIGINS "$web_url"
  else
    set_env CORS_ORIGINS "http://localhost:5173,$web_url"
  fi
}

# Network setting of an existing .env (addresses are rewritten when TLS is turned on/off).
current_exposure() {
  [[ "$(get_env AKORT_LAN_BIND)" == 127.0.0.1 || -z "$(get_env AKORT_LAN_BIND)" ]] \
    && echo local || echo lan
}

FRESH=0
if [[ ! -f "$ENV_FILE" ]]; then
  FRESH=1
  cp "$EXAMPLE" "$ENV_FILE"
  chmod 600 "$ENV_FILE"
  [[ -n "$PROFILE" ]] || PROFILE="$("$ROOT/scripts/compose.sh" --detect-profile)"
  ADMIN_PASSWORD="$(random_secret 12)"
  set_env SECRET_KEY "$(random_secret 32)"
  set_env ENCRYPTION_KEY "$(random_secret 32)"
  set_env POSTGRES_PASSWORD "$(random_secret 24)"
  set_env MINIO_ROOT_PASSWORD "$(random_secret 24)"
  set_env GRAFANA_PASSWORD "$(random_secret 16)"
  set_env REDIS_PASSWORD "$(random_secret 24)"
  set_env HOST_AGENT_TOKEN "$(random_secret 24)"
  set_env ALERT_WEBHOOK_TOKEN "$(random_secret 24)"
  set_env SEED_ADMIN_PASSWORD "$ADMIN_PASSWORD"
  set_env LOCAL_MODELS_DIR "$MODELS_DEFAULT"
  set_env AKORT_PROFILE "$PROFILE"
  set_env COMPUTE_PROVIDER "$(provider_for "$PROFILE")"
  case "$PROFILE" in
    # Local development: demo accounts with known passwords are handy and
    # are not exposed to the outside.
    mac|demo) set_env SEED_DEMO_USERS true ;;
    *) set_env SEED_DEMO_USERS false ;;
  esac
  if [[ -z "$EXPOSURE" ]]; then
    # The Spark in the office is a server; other profiles are local by default.
    [[ "$PROFILE" == spark ]] && EXPOSURE=lan || EXPOSURE=local
  fi
  # On a network-open install, session tokens and passwords travel encrypted
  # over the office network: TLS is on by default.
  [[ -n "$TLS" ]] || { [[ "$EXPOSURE" == lan ]] && TLS=1 || TLS=0; }
  set_env AKORT_TLS "$TLS"
  apply_exposure "$EXPOSURE"
  echo ".env created (profile: $PROFILE; secrets generated at random)."
else
  if [[ -n "$PROFILE" && "$(get_env AKORT_PROFILE)" != "$PROFILE" ]]; then
    set_env AKORT_PROFILE "$PROFILE"
    set_env COMPUTE_PROVIDER "$(provider_for "$PROFILE")"
    echo "Profile saved as '$PROFILE' (COMPUTE_PROVIDER=$(provider_for "$PROFILE"))."
  fi
  if [[ -n "$TLS" && "$(get_env AKORT_TLS)" != "$TLS" ]]; then
    set_env AKORT_TLS "$TLS"
    [[ -n "$EXPOSURE" ]] || { EXPOSURE="$(current_exposure)"; HOST="$(get_env AKORT_PUBLIC_HOST)"; }
    [[ "$TLS" == 1 ]] && echo "TLS turned on (HTTPS)." || echo "TLS turned off (HTTP)."
  fi
  if [[ -n "$EXPOSURE" ]]; then
    apply_exposure "$EXPOSURE"
    echo "Network setting updated: $EXPOSURE ($(get_env CORS_ORIGINS | awk -F, '{print $NF}'))."
  fi
fi

if [[ "$FRESH" == 0 ]]; then
  # Variables added to .env.example later are carried into the existing .env
  # (with the example's defaults; secrets are not touched).
  added=0
  while IFS= read -r line; do
    [[ "$line" =~ ^[A-Z_][A-Z0-9_]*= ]] || continue
    key="${line%%=*}"
    if ! grep -qE "^${key}=" "$ENV_FILE"; then
      printf '%s\n' "$line" >> "$ENV_FILE"
      echo "new setting added: ${key}"
      added=$((added + 1))
      # The local model dir takes the repo's default path when it first appears; a setting
      # emptied (turned off) by hand is not touched later.
      if [[ "$key" == LOCAL_MODELS_DIR ]]; then
        set_env LOCAL_MODELS_DIR "$MODELS_DEFAULT"
        echo "  LOCAL_MODELS_DIR=$MODELS_DEFAULT (local models and uploads)"
      fi
    fi
  done < "$EXAMPLE"
  # SECRET_KEY may have been left empty in a hand-edited .env: it cannot stay empty
  # because credentials stored encrypted depend on this key.
  if [[ -z "$(get_env SECRET_KEY)" ]]; then
    set_env SECRET_KEY "$(random_secret 32)"
    echo "SECRET_KEY was empty; a new key was generated."
  fi
  # The separate key for stored secrets came later. Adding it is safe: old
  # records are still read with SECRET_KEY; new records are encrypted with
  # this key. To migrate the old ones: `make rotate-secrets`.
  if [[ -z "$(get_env ENCRYPTION_KEY)" ]]; then
    set_env ENCRYPTION_KEY "$(random_secret 32)"
    echo "ENCRYPTION_KEY generated (stored secrets no longer share the session key)."
    echo "  After the services restart, move the old records: make rotate-secrets"
  fi
  # The Redis password came later. It is not tied to data (Redis reads the password
  # at startup): it is safe to add to an existing install too.
  if [[ -z "$(get_env REDIS_PASSWORD)" ]]; then
    set_env REDIS_PASSWORD "$(random_secret 24)"
    echo "REDIS_PASSWORD generated (the queue now needs a password)."
  fi
  # The alert receiver's token came later (monitoring profile, Alertmanager).
  if [[ -z "$(get_env ALERT_WEBHOOK_TOKEN)" ]]; then
    set_env ALERT_WEBHOOK_TOKEN "$(random_secret 24)"
    echo "ALERT_WEBHOOK_TOKEN generated (Alertmanager -> platform webhooks)."
  fi
  # Jobs with network egress used to attach to the worker's network (Postgres, Redis).
  if [[ "$(get_env TRAINING_NETWORK)" == akort_internal ]]; then
    set_env TRAINING_NETWORK akort_egress
    echo "TRAINING_NETWORK akort_internal -> akort_egress (job containers cannot reach the database)."
  fi
fi

# On macOS, AirPlay Receiver holds port 5000.
if [[ "$(uname -s)" == Darwin && "$(get_env MLFLOW_PORT)" == 5000 ]]; then
  set_env MLFLOW_PORT 5001
  echo "macOS: MLFLOW_PORT 5000 -> 5001 (AirPlay uses 5000)."
fi

# On Linux, workers reach the Docker socket through the socket's group.
if [[ "$(uname -s)" == Linux && -S /var/run/docker.sock ]] \
    && ! grep -qE '^DOCKER_GID=[0-9]+$' "$ENV_FILE"; then
  set_env DOCKER_GID "$(stat -c %g /var/run/docker.sock)"
  echo "DOCKER_GID added (the Docker socket's group)."
fi

# The local model dir is mounted in compose with `create_host_path: false`: if it is
# missing, the services do not start. The user (uid 1000 = API and job container) creates it.
models_dir="$(get_env LOCAL_MODELS_DIR)"
if [[ -n "$models_dir" && ! -d "$models_dir" ]]; then
  if mkdir -p "$models_dir" 2>/dev/null; then
    echo "Local model directory created: $models_dir"
  else
    echo "WARNING: could not create the local model directory: $models_dir (LOCAL_MODELS_DIR)." >&2
  fi
fi

# If a default secret is left on a network-open install, the API does not start anyway
# (ENVIRONMENT=prod, app/core/config.py). Here we say why, up front.
if [[ "$(get_env ENVIRONMENT)" == prod ]]; then
  weak=()
  for key in SECRET_KEY POSTGRES_PASSWORD MINIO_ROOT_PASSWORD SEED_ADMIN_PASSWORD REDIS_PASSWORD; do
    case "$(get_env "$key")" in
      ""|admin12345|mtp|mtp-minio|change-me-*|dev-only-*) weak+=("$key") ;;
    esac
  done
  if [[ ${#weak[@]} -gt 0 ]]; then
    echo "WARNING: default values on a LAN install: ${weak[*]}." >&2
    echo "  The existing database/MinIO were set up with these passwords; to change them see" >&2
    echo "  docs/install.md, 'Opening an existing install to the network'." >&2
  fi
fi

if [[ "$FRESH" == 1 ]]; then
  echo
  echo "First administrator: $(get_env SEED_ADMIN_EMAIL) / $ADMIN_PASSWORD"
  echo "(The password is also in .env as SEED_ADMIN_PASSWORD; change it in the web UI"
  echo " after the first sign-in.)"
fi
