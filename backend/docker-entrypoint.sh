#!/usr/bin/env bash
# API container'i: migration'lari uygula, sablonlari senkronize et, sunucuyu baslat.
set -euo pipefail

echo "[entrypoint] Alembic migration'lari uygulaniyor..."
alembic upgrade head

if [[ "${RUN_SEED:-false}" == "true" ]]; then
  echo "[entrypoint] Seed calistiriliyor..."
  python -m app.cli seed || echo "[entrypoint] seed atlandi"
else
  python -m app.cli sync-templates || true
fi

echo "[entrypoint] API baslatiliyor..."
exec "$@"
