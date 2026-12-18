#!/bin/sh
# Downloads the API docs files (Swagger UI, ReDoc) at pinned versions and
# verifies them with sha256. Runs while the API image is built (backend/Dockerfile);
# in development `make docs-assets`. No internet is needed at runtime and the pages
# follow the app's strict CSP (no inline or third-party scripts).
#
# To change a version: update the URLs and the sha256 sums together (download
# from two different CDNs and compare).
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

# ReDoc 2.1.5 pulls the Redocly logo under the sidebar from cdn.redoc.ly
# (no option turns it off; it is an <img>, so CSS does not stop the request). The CSP
# would block it, but so that the page never even tries an outside request, the URL
# becomes an empty data: URL: the logo does not load and ReDoc hides it; the text link stays.
# The checksum above was verified for the unmodified file.
sed 's#https://cdn.redoc.ly/redoc/logo-mini.svg#data:,#' redoc.standalone.js > redoc.standalone.js.tmp
mv redoc.standalone.js.tmp redoc.standalone.js
if grep -q 'cdn\.redoc\.ly' redoc.standalone.js; then
  echo "redoc.standalone.js hala cdn.redoc.ly adresi tasiyor" >&2
  exit 1
fi
