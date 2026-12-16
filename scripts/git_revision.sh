#!/usr/bin/env sh
#
# Derlenen imajlarin kaynak commit'i (build arg GIT_REVISION).
#
# Cikti: 40 haneli commit; calisma agaci kirliyse (islenmemis ya da izlenmeyen
# degisiklik) sonuna "-dirty". Git yoksa ya da depo degilse "unknown".
# Deger OCI `org.opencontainers.image.revision` etiketine ve API/worker
# imajinda AKORT_GIT_REVISION'a yazilir; repro paketi commit'i buradan okur.
set -eu
cd "$(dirname "$0")/.."
if ! sha="$(git rev-parse HEAD 2>/dev/null)"; then
  echo unknown
  exit 0
fi
if [ -n "$(git status --porcelain 2>/dev/null)" ]; then
  echo "${sha}-dirty"
else
  echo "$sha"
fi
