#!/usr/bin/env bash
# Akort restore and restore DRILL.
#
# Usage:
#   scripts/restore.sh --drill backups/<time>
#       Restores the backup into an EMPTY PostgreSQL and an EMPTY MinIO
#       (temporary containers), compares row and object counts with the
#       manifest, then deletes everything. It does NOT touch the running install.
#       It is the only way to know that a backup can really be restored.
#
#   scripts/restore.sh --yes backups/<time>
#       REPLACES the running install's database and objects with the backup.
#       api/worker/web are stopped first and restarted afterwards.
#       Stop workers that run on the host (make worker-host) yourself.
#
# A backup does not count as "working" until it has been restored: run the
# drill as often as you back up (docs/backup.md).
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

MODE=""
ACCEPT_KEY_MISMATCH=0
BACKUP=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    --drill) MODE="drill"; shift ;;
    --yes) MODE="restore"; shift ;;
    --accept-key-mismatch) ACCEPT_KEY_MISMATCH=1; shift ;;
    -h|--help) sed -n '2,17p' "$0" | sed -e 's/^# //' -e 's/^#$//'; exit 0 ;;
    -*) echo "Unknown option: $1 (help: --help)" >&2; exit 2 ;;
    *) BACKUP="$1"; shift ;;
  esac
done
[[ -n "$MODE" ]] || { echo "Choose --drill or --yes (see --help)." >&2; exit 2; }
[[ -f "$BACKUP/manifest.json" ]] || { echo "No manifest: $BACKUP/manifest.json" >&2; exit 1; }
BACKUP="$(cd "$BACKUP" && pwd)"

[[ -f .env ]] || { echo ".env not found; run this in the install directory." >&2; exit 1; }
# shellcheck disable=SC1091
set -a; . ./.env; set +a

PG_IMAGE="pgvector/pgvector:pg16"
BUCKETS=(datasets artifacts exports)
# Katmanlar kurulum profilinden (GPU/Spark/veri dizini). Eskiden yalnizca temel
# dosya kullaniliyordu: veri dizini (AKORT_DATA_DIR) kurulumunda geri yukleme
# named volume'lere, yani YANLIS depoya iniyordu.
COMPOSE=("$ROOT/scripts/compose.sh")
# shellcheck source=scripts/lib_s3.sh
. "$ROOT/scripts/lib_s3.sh"
# MinIO imaji compose'tan okunur (tek kaynak; MINIO_IMAGE ile degisir).
MINIO_IMAGE="$(compose_image minio)"
# Duragan sifreleme aciksa (MINIO_KMS_SECRET_KEY) geri yuklenen nesneler de
# sifreli yazilir; tatbikat MinIO'su ayni anahtarla kalkar.
SSE_ARGS=()
[[ -n "${MINIO_KMS_SECRET_KEY:-}" ]] && SSE_ARGS=(--sse)
manifest() { python3 -c "import json,sys;print(json.load(open('$BACKUP/manifest.json'))$1)"; }

# --- Butunluk ve anahtar denetimi -------------------------------------------
echo "[1/5] Backup integrity..."
EXPECTED_SHA="$(manifest "['db_dump_sha256']")"
ACTUAL_SHA="$(shasum -a 256 "$BACKUP/db.dump" | cut -d' ' -f1)"
if [[ "$EXPECTED_SHA" != "$ACTUAL_SHA" ]]; then
  echo "ERROR: the db.dump checksum does not match the manifest; the backup is damaged." >&2
  exit 1
fi
# shellcheck source=scripts/lib_keys.sh
. "$ROOT/scripts/lib_keys.sh"
# Anahtar ayrimindan sonra sirlari ENCRYPTION_KEY sifreler; eski yedeklerde
# yalnizca SECRET_KEY'in izi vardir.
if ! backup_keys_match "$(manifest ".get('encryption_key_fingerprint', '')")" \
    "$(manifest "['secret_key_fingerprint']")"; then
  # Veri geri gelir ama sifreli sirlar (HF token'i, webhook sirlari)
  # cozulemez; kullanici onlari yeniden girmek zorunda kalir.
  echo "WARNING: none of the keys in .env (ENCRYPTION_KEY, ENCRYPTION_KEY_PREVIOUS, SECRET_KEY)"
  echo "       is the key that encrypted the secrets in this backup."
  echo "       Encrypted secrets are restored but cannot be decrypted (enter them again)."
  if [[ "$MODE" == "restore" && "$ACCEPT_KEY_MISMATCH" != "1" ]]; then
    echo "       To continue anyway, add --accept-key-mismatch." >&2
    exit 1
  fi
  KEY_OK=0
else
  echo "  The fingerprint of the key that encrypts secrets matches."
  KEY_OK=1
fi

ROW_SQL="select table_schema || '.' || table_name,
  (xpath('/row/c/text()', query_to_xml(format('select count(*) as c from %I.%I',
    table_schema, table_name), false, true, '')))[1]::text
from information_schema.tables
where table_schema in ('public', 'mlflow') and table_type = 'BASE TABLE'
order by 1"

compare() {
  # $1: geri yuklenen satir sayilari, $2: geri yuklenen nesne sayilari
  python3 - "$BACKUP/manifest.json" "$1" "$2" <<'PY'
import json, sys
manifest = json.load(open(sys.argv[1]))
rows = dict(l.split("\t") for l in open(sys.argv[2]).read().splitlines() if l)
objs = dict(l.split("\t") for l in open(sys.argv[3]).read().splitlines() if l)
bad = []
for table, count in manifest["row_counts"].items():
    got = int(rows.get(table, -1))
    if got != count:
        bad.append(f"  table {table}: {count} in the backup, {got} restored")
for bucket, count in manifest["object_counts"].items():
    got = int(objs.get(bucket, -1))
    if got != count:
        bad.append(f"  bucket {bucket}: {count} in the backup, {got} restored")
total_rows = sum(manifest["row_counts"].values())
total_objs = sum(manifest["object_counts"].values())
print(f"  Compared {len(manifest['row_counts'])} tables, {total_rows} rows; "
      f"{len(manifest['object_counts'])} buckets, {total_objs} objects.")
if bad:
    print("MISMATCH:")
    print("\n".join(bad))
    sys.exit(1)
print("  Everything matches.")
PY
}

if [[ "$MODE" == "drill" ]]; then
  # --- Tatbikat: gecici, izole kurulum --------------------------------------
  TAG="akort-drill-$$"
  WORK="$(mktemp -d "${TMPDIR:-/tmp}/akort-drill.XXXXXX")"
  DRILL_PW="drill-$(openssl rand -hex 8)"
  cleanup() {
    # -v: PostgreSQL imaji veri dizinini isimsiz volume olarak tanimlar; -v
    # olmadan her tatbikat ~270 MB'lik sahipsiz bir volume birakiyordu.
    docker rm -f -v "$TAG-pg" "$TAG-minio" >/dev/null 2>&1 || true
    docker network rm "$TAG" >/dev/null 2>&1 || true
    # Linux'ta konteynerin yazdigi dosyalar host kullanicisinin olmayabilir
    # (Mac'te Docker Desktop sahipligi cevirir): silinemeyen kalinti
    # konteyner icinden silinir. /tmp cogu Linux'ta tmpfs, yani RAM'dir.
    rm -rf "$WORK" 2>/dev/null || {
      docker run --rm -v "$WORK:/w" --entrypoint sh "$PG_IMAGE" \
        -c 'rm -rf /w/* /w/.[!.]*' >/dev/null 2>&1 || true
      rm -rf "$WORK"
    }
  }
  trap cleanup EXIT
  mkdir -p "$WORK/minio"

  echo "[2/5] Temporary PostgreSQL and MinIO..."
  docker network create "$TAG" >/dev/null
  docker run -d --name "$TAG-pg" --network "$TAG" \
    -e POSTGRES_USER=drill -e POSTGRES_PASSWORD="$DRILL_PW" -e POSTGRES_DB=drill \
    "$PG_IMAGE" >/dev/null
  # Nesne verisi host diskinde: Docker sanal diski ikinci bir kopyayi
  # kaldirmayabilir.
  # --user: nesne dosyalari tatbikati calistiran kullanicinin olur; aksi halde
  # Linux'ta root sahipli kalir ve temizlik silemez (Arch'ta goruldu).
  docker run -d --name "$TAG-minio" --network "$TAG" --user "$(id -u):$(id -g)" \
    -e MINIO_ROOT_USER=drill -e MINIO_ROOT_PASSWORD="$DRILL_PW" \
    -e MINIO_KMS_SECRET_KEY="${MINIO_KMS_SECRET_KEY:-}" \
    -v "$WORK/minio:/data" "$MINIO_IMAGE" server /data >/dev/null
  for _ in $(seq 1 60); do
    docker exec "$TAG-pg" pg_isready -U drill -d drill >/dev/null 2>&1 && break
    sleep 1
  done

  echo "[3/5] Restoring the database..."
  START=$(date +%s)
  # --exit-on-error: sessizce yarim kalan bir geri yukleme, tatbikatin
  # yakalamasi gereken seyin ta kendisidir.
  docker exec -i "$TAG-pg" pg_restore -U drill -d drill --no-owner --exit-on-error < "$BACKUP/db.dump"
  docker exec "$TAG-pg" psql -U drill -d drill -At -F $'\t' -c "$ROW_SQL" > "$WORK/rows.tsv"
  REVISION="$(docker exec "$TAG-pg" psql -U drill -d drill -At -c "select version_num from alembic_version")"

  echo "[4/5] Restoring objects..."
  # Gecici MinIO'nun kimligi: tatbikat kullanicisi (calisan kurulumunki degil).
  export S3_MIRROR_ENDPOINT="http://$TAG-minio:9000"
  export S3_MIRROR_USER=drill S3_MIRROR_PASSWORD="$DRILL_PW"
  s3_mirror "$TAG" "$BACKUP/objects:ro" wait --timeout 60
  for b in "${BUCKETS[@]}"; do
    s3_mirror "$TAG" "$BACKUP/objects:ro" push --bucket "$b" --src "/backup/$b" \
      --meta "/backup/.meta/$b.jsonl" ${SSE_ARGS[@]+"${SSE_ARGS[@]}"}
  done
  s3_mirror "$TAG" "$BACKUP/objects:ro" count "${BUCKETS[@]}" > "$WORK/objects.tsv"
  ELAPSED=$(( $(date +%s) - START ))

  echo "[5/5] Comparing..."
  echo "  alembic: backup $(manifest "['alembic_revision']"), restored $REVISION"
  [[ "$REVISION" == "$(manifest "['alembic_revision']")" ]] || { echo "ERROR: the revision does not match." >&2; exit 1; }
  compare "$WORK/rows.tsv" "$WORK/objects.tsv"
  echo "DRILL PASSED: the restore took ${ELAPSED} s (RTO measurement)."
  [[ "$KEY_OK" == "1" ]] || echo "Note: the key did not match, so encrypted secrets could not have been decrypted."
  exit 0
fi

# --- Gercek geri yukleme -----------------------------------------------------
PG_USER="${POSTGRES_USER:-mtp}"
PG_DB="${POSTGRES_DB:-mtp}"

echo "[2/5] Stopping the services that write..."
"${COMPOSE[@]}" stop api worker-gpu worker-cpu web mlflow >/dev/null 2>&1 || true

echo "[3/5] Restoring the database (existing objects are deleted)..."
"${COMPOSE[@]}" exec -T postgres psql -U "$PG_USER" -d postgres -v ON_ERROR_STOP=1 -c \
  "select pg_terminate_backend(pid) from pg_stat_activity where datname = '$PG_DB' and pid <> pg_backend_pid()" >/dev/null
"${COMPOSE[@]}" exec -T postgres dropdb -U "$PG_USER" "$PG_DB"
"${COMPOSE[@]}" exec -T postgres createdb -U "$PG_USER" "$PG_DB"
"${COMPOSE[@]}" exec -T postgres pg_restore -U "$PG_USER" -d "$PG_DB" --no-owner --exit-on-error < "$BACKUP/db.dump"
"${COMPOSE[@]}" exec -T postgres psql -U "$PG_USER" -d "$PG_DB" -At -F $'\t' -c "$ROW_SQL" > "$BACKUP/.restored_rows.tsv"

echo "[4/5] Restoring objects..."
# MinIO geri yukleme sirasinda ayakta olmali (yazan servisler durduruldu).
"${COMPOSE[@]}" up -d minio >/dev/null
S3_NETWORK="$(compose_network)"
s3_mirror "$S3_NETWORK" "$BACKUP/objects:ro" wait --timeout 60
# --remove: yedekten SONRA yazilmis nesneler de silinir; aksi halde
# veritabaninin bilmedigi yetim nesneler kalirdi.
for b in "${BUCKETS[@]}"; do
  s3_mirror "$S3_NETWORK" "$BACKUP/objects:ro" push --bucket "$b" --src "/backup/$b" \
    --meta "/backup/.meta/$b.jsonl" --remove ${SSE_ARGS[@]+"${SSE_ARGS[@]}"}
done
s3_mirror "$S3_NETWORK" "$BACKUP/objects:ro" count "${BUCKETS[@]}" > "$BACKUP/.restored_objects.tsv"

echo "[5/5] Comparing and restarting..."
compare "$BACKUP/.restored_rows.tsv" "$BACKUP/.restored_objects.tsv"
rm -f "$BACKUP/.restored_rows.tsv" "$BACKUP/.restored_objects.tsv"
"${COMPOSE[@]}" up -d >/dev/null
echo "RESTORE DONE. The queue is not in the backup: jobs that were running show as 'orphaned'."
