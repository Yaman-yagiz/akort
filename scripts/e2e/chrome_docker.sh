#!/bin/sh
# Chromium in Docker: if Chrome is not installed on the machine (Arch), pass this to
# the UI walkthrough as CHROME_BIN:
#
#   CHROME_BIN=scripts/e2e/chrome_docker.sh backend/.venv/bin/python scripts/e2e/ui_walkthrough.py
#
# The walkthrough starts Chrome with a debugging port and creates and deletes the
# profile dir itself; the container uses the host network (the port and the platform's
# localhost address stay the same) and mounts the profile dir at the same path. When
# the walkthrough stops it, `docker run` forwards the signal to Chromium; the container is deleted.
set -eu

image="${CHROME_DOCKER_IMAGE:-zenika/alpine-chrome:with-puppeteer}"
profile=""
for arg in "$@"; do
  case "$arg" in
    --user-data-dir=*) profile="${arg#--user-data-dir=}" ;;
  esac
done
[ -n "$profile" ] || { echo "--user-data-dir verilmedi" >&2; exit 2; }
mkdir -p "$profile"

exec docker run --rm --network host --shm-size 1g \
  --user "$(id -u):$(id -g)" -e HOME=/tmp \
  -v "$profile:$profile" \
  --entrypoint chromium-browser "$image" \
  --no-sandbox --disable-dev-shm-usage "$@"
