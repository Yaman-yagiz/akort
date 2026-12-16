#!/bin/sh
# API belgelerinin (Swagger UI, ReDoc) dosyalarini sabit surumle indirir ve
# sha256 ile dogrular. API imaji derlenirken calisir (backend/Dockerfile);
# gelistirmede `make docs-assets`. Calisma aninda internet gerekmez ve sayfalar
# uygulamanin siki CSP'sine uyar (satir ici ya da yabanci betik yok).
#
# Surum degistirmek: URL'leri ve sha256'lari birlikte guncelleyin (iki ayri
# CDN'den indirip karsilastirin).
set -eu
dir="${1:?kullanim: fetch_docs_assets.sh <hedef-dizin>}"
mkdir -p "$dir"
cd "$dir"
while read -r sum file url; do
  [ -n "$sum" ] || continue
  curl -fsSL --retry 3 -o "$file.tmp" "$url"
  echo "$sum  $file.tmp" | sha256sum -c - >/dev/null
  mv "$file.tmp" "$file"
  echo "ok $file"
done <<'LIST'
c2e4a9ef08144839ff47c14202063ecfe4e59e70a4e7154a26bd50d880c88ba1 swagger-ui-bundle.js https://cdn.jsdelivr.net/npm/swagger-ui-dist@5.17.14/swagger-ui-bundle.js
40170f0ee859d17f92131ba707329a88a070e4f66874d11365e9a77d232f6117 swagger-ui.css https://cdn.jsdelivr.net/npm/swagger-ui-dist@5.17.14/swagger-ui.css
be5c3330c8c35b8fceb29a5b7552ad45bffc2fd9494fe2e1a82fa94179eb5f8f redoc.standalone.js https://cdn.jsdelivr.net/npm/redoc@2.1.5/bundles/redoc.standalone.js
LIST

# ReDoc 2.1.5 kenar cubugunun altindaki Redocly logosunu cdn.redoc.ly'den ceker
# (secenekle kapatilamiyor; <img> oldugu icin CSS de istegi durdurmaz). CSP
# engellerdi ama sayfa disari istek hic denemesin diye adres bos bir data:
# adresine cevrilir: logo yuklenmez ve ReDoc onu gizler, metin baglantisi kalir.
# Ozet yukarida degistirilmemis dosya icin dogrulandi.
sed 's#https://cdn.redoc.ly/redoc/logo-mini.svg#data:,#' redoc.standalone.js > redoc.standalone.js.tmp
mv redoc.standalone.js.tmp redoc.standalone.js
if grep -q 'cdn\.redoc\.ly' redoc.standalone.js; then
  echo "redoc.standalone.js hala cdn.redoc.ly adresi tasiyor" >&2
  exit 1
fi
