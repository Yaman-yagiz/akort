#!/bin/sh
# Picks HTTP or HTTPS mode (after the templates are written in 20-envsubst).
set -eu

dir=/etc/nginx/conf.d/akort
mkdir -p "$dir"

if [ "${AKORT_TLS:-0}" = "1" ]; then
  for file in server.crt server.key; do
    if [ ! -s "/etc/nginx/tls/$file" ]; then
      echo "[akort] TLS is on but /etc/nginx/tls/$file is missing. On the server: make certs" >&2
      exit 1
    fi
  done
  port="${AKORT_WEB_TLS_PORT:-443}"
  suffix=""
  [ "$port" = "443" ] || suffix=":$port"
  # 80 only redirects; the health check stays on HTTP.
  cat > "$dir/http-mode.conf" <<CONF
location = /nginx-health {
    access_log off;
    default_type text/plain;
    return 200 "ok\n";
}
location / {
    return 301 https://\$host$suffix\$request_uri;
}
CONF
  # HSTS only makes sense on HTTPS; through the header files it goes everywhere.
  # The value comes from the map in default.conf: localhost does not get it (the
  # browser would force HTTPS on all its ports and break local tools).
  for headers in security-headers.conf docs-headers.conf; do
    echo 'add_header Strict-Transport-Security $akort_hsts always;' \
      >> "$dir/$headers"
  done
  cp /etc/nginx/akort-tls/tls-servers.conf "$dir/tls-servers.conf"
  echo "[akort] HTTPS on (UI :443 -> host $port, S3 :9443)"
else
  printf 'include %s/app.conf;\n' "$dir" > "$dir/http-mode.conf"
  : > "$dir/tls-servers.conf"
  echo "[akort] HTTP mode (TLS off)"
fi
