#!/usr/bin/env bash
# backup.sh ve restore.sh'in ortak yardimcilari (kaynak alinir, calistirilmaz).
#
# Nesne kopyalama `mc` imajiyla yapiliyordu; `quay.io/minio/mc` 2025-10'dan
# beri anonim cekilemiyor (BUG-DEPLOY-1). Artik platformun KENDI API imaji
# (boto3 kurulu) ile scripts/s3_mirror.py calistirilir: yeni bir imaja
# bagimlilik yok ve her S3 uyumlu sunucuyla calisir.
#
# Imaj ve ag adi compose yapilandirmasindan okunur (tek kaynak): proje adi,
# MINIO_IMAGE ya da imaj etiketi degisse de betik ayni kalir.
#
# Beklenen: $ROOT (depo koku), COMPOSE (dizi: scripts/compose.sh), .env
# kaynak alinmis (MINIO_ROOT_USER / MINIO_ROOT_PASSWORD).

_compose_json() {
  if [[ -z "${_COMPOSE_JSON:-}" ]]; then
    _COMPOSE_JSON="$("${COMPOSE[@]}" config --format json)"
  fi
  printf '%s' "$_COMPOSE_JSON"
}

# compose_image <servis>: servisin imaj adi (or. minio, api)
compose_image() {
  _compose_json | python3 -c 'import json,sys; print(json.load(sys.stdin)["services"][sys.argv[1]]["image"])' "$1"
}

# compose_network: ic agin gercek adi (proje adiyla ya da `name:` ile)
compose_network() {
  _compose_json | python3 -c 'import json,sys; print(json.load(sys.stdin)["networks"]["internal"]["name"])'
}

# s3_mirror <ag> <host-dizini[:ro]> <s3_mirror.py argumanlari...>
# Dizin konteynerde /backup'tir. Kimlik bilgileri komut satirinda DEGIL
# ortamda gecer (`ps` ciktisinda gorunmez).
s3_mirror() {
  local network="$1" mount="$2" mode="rw"
  shift 2
  if [[ "$mount" == *:ro ]]; then
    mode="ro"
    mount="${mount%:ro}"
  fi
  local image
  image="$(compose_image api)"
  if ! docker image inspect "$image" >/dev/null 2>&1; then
    echo "ERROR: the API image ($image) is not on this machine; build it first with 'make up'." >&2
    return 1
  fi
  AWS_ACCESS_KEY_ID="${S3_MIRROR_USER:-${MINIO_ROOT_USER:-}}" \
  AWS_SECRET_ACCESS_KEY="${S3_MIRROR_PASSWORD:-${MINIO_ROOT_PASSWORD:-}}" \
    docker run --rm --network "$network" \
      --user "$(id -u):$(id -g)" -e HOME=/tmp \
      -e AWS_ACCESS_KEY_ID -e AWS_SECRET_ACCESS_KEY \
      -v "$ROOT/scripts/s3_mirror.py:/s3_mirror.py:ro" \
      -v "$mount:/backup:$mode" \
      --entrypoint python "$image" /s3_mirror.py \
      --endpoint "${S3_MIRROR_ENDPOINT:-http://minio:9000}" "$@"
}
