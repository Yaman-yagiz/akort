#!/bin/sh
# Docker'daki Chromium: makinede Chrome kurulu degilse (Arch) arayuz gezintisine
# CHROME_BIN olarak verilir:
#
#   CHROME_BIN=scripts/e2e/chrome_docker.sh backend/.venv/bin/python scripts/e2e/ui_walkthrough.py
#
# Gezinti Chrome'u bir hata ayiklama portuyla baslatir ve profil dizinini
# kendisi yaratip siler; konteyner host agini kullanir (port ve platformun
# localhost adresi ayni kalir) ve profil dizini ayni yolla baglanir. Gezinti
# sureci sonlandirinca `docker run` sinyali Chromium'a iletir, konteyner silinir.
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
