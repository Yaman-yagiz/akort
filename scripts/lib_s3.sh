#!/usr/bin/env bash
# Shared helpers of backup.sh and restore.sh (sourced, not executed).
#
# Object copying used the `mc` image; `quay.io/minio/mc` cannot be pulled
# anonymously since 2025-10 (BUG-DEPLOY-1). Now scripts/s3_mirror.py runs in the
# platform's OWN API image (boto3 installed): no dependency on a new image,
# and it works with any S3-compatible server.
#
# The image and network names are read from the compose configuration (single source):
# the script stays the same even if the project name, MINIO_IMAGE or image tag changes.
#
# Expects: $ROOT (repo root), COMPOSE (array: scripts/compose.sh), .env
# sourced (MINIO_ROOT_USER / MINIO_ROOT_PASSWORD).

_compose_json() {
  if [[ -z "${_COMPOSE_JSON:-}" ]]; then
    _COMPOSE_JSON="$("${COMPOSE[@]}" config --format json)"
  fi
  printf '%s' "$_COMPOSE_JSON"
}

# compose_image <service>: the service's image name (e.g. minio, api)
compose_image() {
  _compose_json | python3 -c 'import json,sys; print(json.load(sys.stdin)["services"][sys.argv[1]]["image"])' "$1"
}

# compose_network: real name of the internal network (from the project name or `name:`)
compose_network() {
  _compose_json | python3 -c 'import json,sys; print(json.load(sys.stdin)["networks"]["internal"]["name"])'
}

# s3_mirror <network> <host-dir[:ro]> <s3_mirror.py arguments...>
# The directory is /backup in the container. Credentials are passed in the
# environment, NOT on the command line (not visible in `ps` output).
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
