#!/usr/bin/env bash
#
# Checks data-at-rest encryption (docs/install.md, "Encryption at rest").
# Two layers are checked:
#
#   1. Disk: is persistent data (AKORT_DATA_DIR or Docker's data root, where the
#      PostgreSQL, MinIO, checkpoint and cache volumes live) on LUKS (dm-crypt)?
#   2. Object store: is SSE-S3 on, do the buckets have default encryption, are
#      there unencrypted objects left (`app.cli s3-encryption`)?
#
# Exit 0: both are in place. 1: at least one is missing (what is missing is printed).
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ENV_FILE="${AKORT_ENV_FILE:-$ROOT/.env}"
status=0

data_dir=""
if [[ -f "$ENV_FILE" ]]; then
  data_dir="$(grep -E '^AKORT_DATA_DIR=' "$ENV_FILE" | tail -n 1 | cut -d= -f2- | tr -d "\"'")"
fi
[[ -n "$data_dir" ]] || data_dir="$(docker info -f '{{.DockerRootDir}}' 2>/dev/null)"

echo "== Disk"
if [[ -z "$data_dir" ]]; then
  echo "  ERROR: data directory not found (no AKORT_DATA_DIR, Docker did not answer)."
  status=1
elif [[ "$(uname -s)" != Linux ]]; then
  echo "  Skipped: the disk check is Linux-only (use FileVault on macOS)."
else
  source_device="$(findmnt -n -o SOURCE --target "$data_dir" 2>/dev/null | head -n 1)"
  # lsblk -s: the chain from the device to the disk; there must be a `crypt` layer
  # in between (LUKS directly or LVM-on-LUKS).
  if [[ -n "$source_device" ]] && lsblk -s -n -o TYPE "$source_device" 2>/dev/null | grep -qx crypt; then
    echo "  OK: $data_dir is on an encrypted device ($source_device)."
  else
    echo "  MISSING: $data_dir is not on an encrypted device (${source_device:-unknown})."
    echo "         PostgreSQL (including pgvector) and MinIO data sit on disk in plain form."
    status=1
  fi
fi

echo "== Object store"
report_file="$(mktemp)"
trap 'rm -f "$report_file"' EXIT
if "$ROOT/scripts/compose.sh" exec -T api python -m app.cli s3-encryption >"$report_file" 2>/dev/null; then
  echo "  OK: SSE-S3 is on, every bucket has default encryption, no unencrypted objects."
else
  python3 - "$report_file" 2>/dev/null <<'PY' || echo "  ERROR: could not read the status (is the API running and the image current? make up)."
import json, sys
# The output can be mixed with log lines (logs also go to stdout); the report is
# the indented JSON block that starts with a line holding only "{".
lines = open(sys.argv[1], encoding="utf-8").read().splitlines()
report = json.loads("\n".join(lines[lines.index("{"):]))
if not report["enabled"]:
    print("  MISSING: SSE-S3 is off (no MINIO_KMS_SECRET_KEY in .env).")
for bucket, entry in report["buckets"].items():
    if not entry["default_encryption"] or entry["unencrypted"]:
        print(f"  {bucket}: default encryption {entry['default_encryption'] or 'NONE'}, "
              f"unencrypted objects {entry['unencrypted']}/{entry['objects']}")
if report["enabled"]:
    print("  To encrypt existing objects: make encrypt-objects")
PY
  status=1
fi
exit "$status"
