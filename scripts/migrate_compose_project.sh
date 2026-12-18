#!/usr/bin/env bash
# Moves an install to a new compose project name WITHOUT losing data.
# Default: DaVinci -> Akort (`davinci` -> `akort`). Also works for the older
# `mtp` -> `davinci` move (`--from mtp --to davinci`).
#
# The project name is the product name (`name: akort`): containers akort-<service>-N,
# network akort_internal, volumes akort_<name>. Docker cannot rename volumes, so the
# data in the old `<from>_<name>` volumes (database, objects, checkpoints, HF cache...)
# is COPIED into new `<to>_<name>` volumes.
#
# Usage (from the repository root):
#   scripts/migrate_compose_project.sh --dry-run   # print the plan, change nothing
#   scripts/migrate_compose_project.sh             # copy (+ .env and image tags)
#
# Options:
#   --dry-run       Change nothing; print the plan.
#   --from <name>   Old project name (default: davinci)
#   --to <name>     New project name (default: akort)
#   --no-env        Do not touch .env.
#   --no-retag      Do not add `<to>/*` tags to local `<from>/*` images.
#
# Rules:
#   - It STOPS if a RUNNING container uses an old volume: stop the old stack first
#     (WITHOUT deleting volumes):
#       docker compose -p davinci --env-file .env -f infra/docker-compose.yml --profile monitoring down
#   - It copies into a target volume that is missing or EMPTY; it STOPS if the target
#     is NOT empty (nothing is overwritten). File count and size are compared after
#     the copy.
#   - It NEVER deletes the old volumes. Delete them yourself once the new install
#     checks out (the commands are printed at the end).
#   - .env is backed up, then ONLY these lines change: COMPOSE_PROJECT_NAME,
#     TRAINING_NETWORK, TRAINING_ISOLATED_NETWORK, OTEL_SERVICE_NAME, values of
#     *_IMAGE keys that start with `<from>/`, and the key names `<FROM>_*` ->
#     `<TO>_*` (e.g. DAVINCI_PROFILE -> AKORT_PROFILE). Secrets are never touched,
#     even when a password happens to contain the old name.
#   - Adding an image tag keeps the old tag; the training images do not need to
#     be rebuilt.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

FROM="davinci"
TO="akort"
DRY_RUN=0
UPDATE_ENV=1
RETAG=1
HELPER_IMAGE="${HELPER_IMAGE:-alpine}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --dry-run) DRY_RUN=1; shift ;;
    --from) FROM="$2"; shift 2 ;;
    --to) TO="$2"; shift 2 ;;
    --no-env) UPDATE_ENV=0; shift ;;
    --no-retag) RETAG=0; shift ;;
    -h|--help) sed -n '2,37p' "$0" | sed -e 's/^# //' -e 's/^#$//'; exit 0 ;;
    *) echo "Unknown option: $1" >&2; exit 2 ;;
  esac
done

# Volumes defined by compose (infra/docker-compose.yml `volumes:`).
VOLUMES=(postgres-data redis-data minio-data prometheus-data grafana-data alertmanager-data hf-cache checkpoint-data workspaces engine-cache)

say() { printf '%s\n' "$*"; }
run() {
  if [[ "$DRY_RUN" == "1" ]]; then
    say "  [dry-run] $*"
  else
    "$@"
  fi
}

volume_exists() { docker volume inspect "$1" >/dev/null 2>&1; }

# Is it empty: empty if there is not even one entry. A missing volume counts as empty.
volume_empty() {
  volume_exists "$1" || return 0
  [[ -z "$(docker run --rm -v "$1":/v:ro "$HELPER_IMAGE" ls -A /v | head -n 1)" ]]
}

# "<file count> <bytes>": sum of the REAL file sizes (stat %s).
# `du` counts the blocks allocated on disk; Postgres's preallocated and sparse
# files hold different blocks in the copy, so `du` differs even when the content is
# the same (that is why the live migration stopped on a false alarm; md5 matched).
volume_stats() {
  docker run --rm -v "$1":/v:ro "$HELPER_IMAGE" \
    sh -c 'printf "%s %s\n" "$(find /v -type f | wc -l)" "$(find /v -type f -exec stat -c %s {} + | awk "{s+=\$1} END {print s+0}")"'
}

in_use_by() { docker ps -q --filter "volume=$1"; }

command -v docker >/dev/null || { echo "docker is required." >&2; exit 1; }
docker info >/dev/null 2>&1 || { echo "Docker is not running." >&2; exit 1; }

say "Compose project: ${FROM} -> ${TO}$([[ $DRY_RUN == 1 ]] && echo ' (dry-run)')"
say ""

# --- 1. Preconditions ----------------------------------------------------------
PLAN=()
BLOCKED=0
say "[1/4] Volumes"
for name in "${VOLUMES[@]}"; do
  src="${FROM}_${name}"
  dst="${TO}_${name}"
  if [[ "$name" == "redis-data" && "$FROM" == "davinci" ]]; then
    # Akort runs Valkey, which cannot read Redis 7.4's data (RDB format 12) and
    # would not start. The volume only holds transient state (queues, leases,
    # rate limits); jobs still queued are picked up again from PostgreSQL.
    say "  -      $src skipped: Valkey starts empty (queue and transient state only)"
    continue
  fi
  if ! volume_exists "$src"; then
    say "  -      $src missing (skipped)"
    continue
  fi
  users="$(in_use_by "$src")"
  if [[ -n "$users" ]]; then
    say "  ERROR  $src is in use by these containers: $(docker ps --filter "volume=$src" --format '{{.Names}}' | tr '\n' ' ')"
    BLOCKED=1
    continue
  fi
  if volume_empty "$dst"; then
    say "  copy   $src -> $dst"
    PLAN+=("$name")
  else
    say "  ERROR  $dst is NOT empty; it will not be overwritten."
    BLOCKED=1
  fi
done

if [[ "$BLOCKED" == "1" ]]; then
  say ""
  say "Stopped: fix the ERROR lines above. To stop the old stack without deleting"
  say "its volumes:"
  say "  docker compose -p ${FROM} --env-file .env -f infra/docker-compose.yml --profile monitoring down"
  say "If you mean to delete a non-empty target volume: docker volume rm <name>"
  exit 1
fi

# --- 2. Copy ---------------------------------------------------------------------
say ""
say "[2/4] Copy"
for name in ${PLAN[@]+"${PLAN[@]}"}; do
  src="${FROM}_${name}"
  dst="${TO}_${name}"
  # Compose labels: the new project treats this volume as one it "created itself".
  if ! volume_exists "$dst"; then
    run docker volume create \
      --label "com.docker.compose.project=${TO}" \
      --label "com.docker.compose.volume=${name}" \
      "$dst" >/dev/null
  fi
  # cp -a: ownership, permissions and timestamps are kept (Postgres uid 999,
  # application uid 1000).
  run docker run --rm -v "$src":/from:ro -v "$dst":/to "$HELPER_IMAGE" cp -a /from/. /to/
  if [[ "$DRY_RUN" == "0" ]]; then
    before="$(volume_stats "$src")"
    after="$(volume_stats "$dst")"
    if [[ "$before" != "$after" ]]; then
      say "  ERROR  $src ($before) and $dst ($after) differ. The old volume was not touched."
      exit 1
    fi
    say "  done   $dst  (files, bytes: $after)"
  fi
done

# --- 3. .env ---------------------------------------------------------------------
say ""
say "[3/4] .env"
if [[ "$UPDATE_ENV" == "1" && -f .env ]]; then
  # Line by line, a fixed list of keys. A blind text replace would also rewrite a
  # password that happens to contain the old name.
  rewrite_env() { # rewrite_env <apply 0|1>
    python3 - "$FROM" "$TO" "$1" <<'PYENV'
import re, sys
from pathlib import Path

old, new, apply = sys.argv[1], sys.argv[2], sys.argv[3] == "1"
old_key, new_key = old.upper() + "_", new.upper() + "_"
env = Path(".env")
lines = env.read_text(encoding="utf-8").splitlines(keepends=True)
out, notes = [], []
for line in lines:
    match = re.match(r"^([A-Za-z_][A-Za-z0-9_]*)=(.*?)(\r?\n)?$", line)
    if not match:
        out.append(line)
        continue
    key, value, end = match.group(1), match.group(2), match.group(3) or ""
    new_value = value
    if key == "COMPOSE_PROJECT_NAME" and value.strip() == old:
        new_value = new
    elif key in {"TRAINING_NETWORK", "TRAINING_ISOLATED_NETWORK"} and value.startswith(old + "_"):
        new_value = new + value[len(old):]
    elif key == "OTEL_SERVICE_NAME" and (value == old or value.startswith(old + "-")):
        new_value = new + value[len(old):]
    elif key.endswith("_IMAGE") and value.startswith(old + "/"):
        new_value = new + value[len(old):]
    new_name = new_key + key[len(old_key):] if key.startswith(old_key) else key
    if new_name != key:
        notes.append(f"{key} -> {new_name}")
    if new_value != value:
        notes.append(f"{new_name}: {value} -> {new_value}")
    out.append(f"{new_name}={new_value}{end}")
for note in notes:
    print("  " + note)
if not notes:
    print("  no change needed")
if apply and notes:
    env.write_text("".join(out), encoding="utf-8")
PYENV
  }
  if [[ "$DRY_RUN" == "1" ]]; then
    rewrite_env 0
  else
    backup=".env.bak-$(date -u +%Y%m%dT%H%M%SZ)"
    cp -p .env "$backup"
    rewrite_env 1
    say "  backup: $backup"
  fi
else
  say "  skipped"
fi

# --- 4. Image tags -----------------------------------------------------------------
say ""
say "[4/4] Image tags"
if [[ "$RETAG" == "1" ]]; then
  images="$(docker images --format '{{.Repository}}:{{.Tag}}' | grep -E "^${FROM}/" || true)"
  if [[ -z "$images" ]]; then
    say "  no ${FROM}/* images"
  fi
  for image in $images; do
    target="${TO}/${image#"${FROM}"/}"
    if docker image inspect "$target" >/dev/null 2>&1; then
      say "  exists $target"
    else
      say "  tag    $image -> $target"
      run docker tag "$image" "$target"
    fi
  done
else
  say "  skipped"
fi

say ""
if [[ "$DRY_RUN" == "1" ]]; then
  say "Dry run: nothing changed."
  exit 0
fi
say "Done. Start the new stack (api and web are rebuilt):"
say "  ./run.sh            # or: make up / make up-gpu"
if [[ -n "${PLAN[*]+x}" && -n "${PLAN[*]}" ]]; then
  say ""
  say "THE OLD VOLUMES WERE NOT DELETED. After the new install checks out (sign-in,"
  say "datasets, runs, downloads), delete them yourself if you want:"
  for name in "${PLAN[@]}"; do
    say "  docker volume rm ${FROM}_${name}"
  done
fi
