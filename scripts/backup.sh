#!/usr/bin/env bash
# Akort backup: PostgreSQL (platform + MLflow schema) and the MinIO buckets.
#
# Usage:
#   scripts/backup.sh                       # into ./backups/<time>
#   scripts/backup.sh --dest /mnt/backup    # to another target
#   scripts/backup.sh --skip-checkpoints    # skip checkpoint weights
#
# Order MATTERS: database first, then objects. Every object the database
# snapshot refers to is then present in the object copy taken afterwards. In
# the other order, a checkpoint written in between could be in the database
# but missing from the object copy.
#
# SECRET_KEY is NOT written to the backup. Encrypted secrets in the database
# (HF/Kaggle tokens, webhook secrets) are decrypted with the encryption key;
# putting the key next to the encrypted data would defeat the encryption. Only
# the key's FINGERPRINT goes into the backup, so a restore can tell whether
# the right key is at hand. Keep the key somewhere else (a password manager) -
# see docs/backup.md.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

DEST=""
SKIP_CHECKPOINTS=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --dest) DEST="$2"; shift 2 ;;
    --skip-checkpoints) SKIP_CHECKPOINTS=1; shift ;;
    -h|--help) sed -n '2,19p' "$0" | sed -e 's/^# //' -e 's/^#$//'; exit 0 ;;
    *) echo "Unknown option: $1 (help: --help)" >&2; exit 2 ;;
  esac
done

[[ -f .env ]] || { echo ".env not found; run this in the install directory." >&2; exit 1; }
# shellcheck disable=SC1091
set -a; . ./.env; set +a

PG_USER="${POSTGRES_USER:-mtp}"
PG_DB="${POSTGRES_DB:-mtp}"
BUCKETS=(datasets artifacts exports)
# Katmanlar kurulum profilinden (GPU/Spark/veri dizini). Eskiden yalnizca temel
# dosya kullaniliyordu: veri dizini (AKORT_DATA_DIR) kurulumunda geri yukleme
# named volume'lere, yani YANLIS depoya iniyordu.
COMPOSE=("$ROOT/scripts/compose.sh")
# shellcheck source=scripts/lib_s3.sh
. "$ROOT/scripts/lib_s3.sh"

STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
DEST="${DEST:-$ROOT/backups}/$STAMP"
mkdir -p "$DEST/objects"
echo "Backup target: $DEST"

# --- 1. Veritabani ---------------------------------------------------------
echo "[1/4] PostgreSQL dump..."
# Satir sayilari: geri yukleme tatbikati bunlarla karsilastirir. Dokum ve sayim
# AYNI anlik goruntuden alinir (pg_export_snapshot + pg_dump --snapshot). Eskiden
# sayim dokumden sonra ayri bir oturumda yapiliyordu; canli sistemde arada yazilan
# satir (Spark, egitim koserken gpu_telemetry: yedekte 1487, dokumde 1486)
# tatbikati sahte bir uyusmazlikla dusuruyordu.
ROW_SQL="select table_schema || '.' || table_name,
  (xpath('/row/c/text()', query_to_xml(format('select count(*) as c from %I.%I',
    table_schema, table_name), false, true, '')))[1]::text
from information_schema.tables
where table_schema in ('public', 'mlflow') and table_type = 'BASE TABLE'
order by 1"
# One psql session holds the snapshot open while pg_dump uses it. It talks to
# this script through two named pipes rather than `coproc`, which macOS's
# bash 3.2 does not have.
TX_DIR="$(mktemp -d)"
trap 'exec 7>&- 8<&- 2>/dev/null; rm -rf "$TX_DIR"' EXIT
mkfifo "$TX_DIR/in" "$TX_DIR/out"
"${COMPOSE[@]}" exec -T postgres psql -U "$PG_USER" -d "$PG_DB" -At -F $'\t' \
  -v ON_ERROR_STOP=1 < "$TX_DIR/in" > "$TX_DIR/out" &
TX_PID=$!
exec 7> "$TX_DIR/in" 8< "$TX_DIR/out"
printf '%s\n' '\set QUIET on' 'begin isolation level repeatable read read only;' \
  'select pg_export_snapshot();' >&7
SNAPSHOT=""
while IFS= read -r -t 60 line <&8; do
  if [[ "$line" =~ ^[0-9A-F]+-[0-9A-F]+-[0-9]+$ ]]; then SNAPSHOT="$line"; break; fi
done
if [[ -z "$SNAPSHOT" ]]; then
  echo "ERROR: could not take a database snapshot." >&2
  exit 1
fi
# -Fc: sikistirilmis, pg_restore ile secici geri yuklenebilir bicim.
# Platform ve MLflow semalari AYNI veritabaninda; tek dump ikisini de kapsar.
"${COMPOSE[@]}" exec -T postgres pg_dump -U "$PG_USER" -d "$PG_DB" -Fc --no-owner \
  --snapshot="$SNAPSHOT" > "$DEST/db.dump"
printf '%s;\n' "$ROW_SQL" "select '__end__'" >&7
: > "$DEST/row_counts.tsv"
while IFS= read -r -t 600 line <&8; do
  [[ "$line" == "__end__" ]] && break
  printf '%s\n' "$line" >> "$DEST/row_counts.tsv"
done
printf '%s\n' 'commit;' '\q' >&7
exec 7>&- 8<&-
wait "$TX_PID" 2>/dev/null || true
if [[ ! -s "$DEST/row_counts.tsv" ]]; then
  echo "ERROR: could not read the row counts." >&2
  exit 1
fi
REVISION="$("${COMPOSE[@]}" exec -T postgres psql -U "$PG_USER" -d "$PG_DB" -At \
  -c "select version_num from alembic_version")"

# --- 2. Nesneler -----------------------------------------------------------
# `mc` imaji (quay.io/minio/mc) artik cekilemiyor; kopyalama platformun API
# imajindaki boto3 ile yapilir (scripts/s3_mirror.py, scripts/lib_s3.sh).
echo "[2/4] Object store (S3) buckets..."
EXCLUDE=()
if [[ "$SKIP_CHECKPOINTS" == "1" ]]; then
  # Terfi etmis bir versiyonun agirliklari da checkpoint'tir; atlanirsa
  # o model yeniden egitilmeden export edilemez. Bilincli secim olmali.
  EXCLUDE=(--exclude 'runs/*/checkpoints/*')
  echo "  WARNING: skipping checkpoint weights; promoted models would need retraining."
fi
S3_NETWORK="$(compose_network)"
for b in "${BUCKETS[@]}"; do
  mkdir -p "$DEST/objects/$b"
  s3_mirror "$S3_NETWORK" "$DEST/objects" pull --bucket "$b" --dest "/backup/$b" \
    --meta "/backup/.meta/$b.jsonl" ${EXCLUDE[@]+"${EXCLUDE[@]}"}
done
s3_mirror "$S3_NETWORK" "$DEST/objects" count "${BUCKETS[@]}" > "$DEST/source_counts.tsv"

# Kopyadaki nesneler HOST'ta sayilir; kaynaktaki sayi ile karsilastirilir.
# Sayim hatasi sessizce 0 yazsaydi, tatbikat bos bir manifest ile
# "basarili" gorunurdu. (Meta veri `.meta/` altindadir; kova dizini disinda.)
: > "$DEST/object_counts.tsv"
for b in "${BUCKETS[@]}"; do
  count="$(find "$DEST/objects/$b" -type f | wc -l | tr -d ' ')"
  printf '%s\t%s\n' "$b" "$count" >> "$DEST/object_counts.tsv"
  source_count="$(awk -F'\t' -v b="$b" '$1 == b {print $2}' "$DEST/source_counts.tsv")"
  if [[ "$SKIP_CHECKPOINTS" != "1" && "$count" != "$source_count" ]]; then
    echo "ERROR: $b has $source_count objects at the source and $count in the copy." >&2
    exit 1
  fi
done
rm -f "$DEST/source_counts.tsv"

# --- 3. Anahtar parmak izi -------------------------------------------------
echo "[3/4] Manifest..."
# shellcheck source=scripts/lib_keys.sh
. "$ROOT/scripts/lib_keys.sh"
KEY_FP="$(key_fingerprint "${SECRET_KEY:-}")"
# Sirlari sifreleyen anahtar (anahtar ayrimindan sonra ENCRYPTION_KEY).
ENC_FP="$(key_fingerprint "$(encryption_master)")"
DUMP_SHA="$(shasum -a 256 "$DEST/db.dump" | cut -d' ' -f1)"
COMMIT="$(git rev-parse --short HEAD 2>/dev/null || echo unknown)"

python3 - "$DEST" "$STAMP" "$REVISION" "$KEY_FP" "$DUMP_SHA" "$COMMIT" "$SKIP_CHECKPOINTS" "$ENC_FP" <<'PY'
import json, sys
from pathlib import Path
dest, stamp, revision, key_fp, dump_sha, commit, skip, enc_fp = sys.argv[1:]
root = Path(dest)
rows = dict(line.split("\t") for line in (root / "row_counts.tsv").read_text().splitlines() if line)
objects = dict(line.split("\t") for line in (root / "object_counts.tsv").read_text().splitlines() if line)
manifest = {
    "format": 1,
    "created_at": stamp,
    "alembic_revision": revision.strip(),
    "git_commit": commit,
    "db_dump_sha256": dump_sha,
    "secret_key_fingerprint": key_fp,
    "encryption_key_fingerprint": enc_fp,
    "checkpoints_included": skip != "1",
    "row_counts": {k: int(v) for k, v in rows.items()},
    "object_counts": {k: int(v) for k, v in objects.items()},
}
(root / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
PY

# --- 4. Ozet ---------------------------------------------------------------
echo "[4/4] Done."
du -sh "$DEST" | awk '{print "  size: " $1}'
echo "  alembic: $REVISION"
echo "  tables: $(wc -l < "$DEST/row_counts.tsv" | tr -d ' ')"
echo "  objects: $(tr '\t' '=' < "$DEST/object_counts.tsv" | tr '\n' ' ')"
echo "  SECRET_KEY fingerprint: $KEY_FP (the key itself is NOT in the backup)"
echo "  Fingerprint of the key that encrypts secrets: $ENC_FP"
