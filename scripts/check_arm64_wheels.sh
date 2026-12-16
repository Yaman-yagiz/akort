#!/usr/bin/env bash
# DGX Spark (aarch64) on denetimi: sabitlenen her bagimlilik zinciri aarch64
# tekerlekleriyle COZULUYOR mu? Kurulum yapmaz, pip'in cozumleyicisini
# `--dry-run` ile hedef platforma gore calistirir.
set -uo pipefail
cd "$(dirname "$0")/.."
PIP="${PIP:-backend/.venv/bin/python -m pip}"
OUT="${OUT:-/tmp/arm64-check}"
mkdir -p "$OUT"
PLATFORMS=()
for v in 17 24 26 27 28 31 34 35 36 38 39; do PLATFORMS+=(--platform "manylinux_2_${v}_aarch64"); done
PLATFORMS+=(--platform manylinux2014_aarch64 --platform linux_aarch64)
failed=0
check() {
  local name=$1 py=$2; shift 2
  if $PIP install --dry-run --ignore-installed --only-binary=:all: "${PLATFORMS[@]}" \
      --python-version "$py" --implementation cp --target "$OUT/t" \
      --report "$OUT/$name.json" -q "$@" >"$OUT/$name.log" 2>&1; then
    count=$(python3 -c "import json;print(len(json.load(open('$OUT/$name.json'))['install']))")
    echo "GECTI  $name (py$py): $count paket"
  else
    failed=1
    echo "KALDI  $name (py$py): $(grep -m1 -E 'ERROR' "$OUT/$name.log")"
  fi
}
check api 3.11 -r backend/requirements.txt
check train-ngc 3.12 -r training/requirements-train-ngc.txt
for extra in embedding vision audio preference tabular; do
  check "train-ngc+$extra" 3.12 -r training/requirements-train-ngc.txt -r "training/requirements-$extra.txt"
done
exit $failed
