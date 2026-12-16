#!/bin/sh
# HTTP ya da HTTPS kipini secer (sablonlar 20-envsubst'te yazildiktan sonra).
set -eu

dir=/etc/nginx/conf.d/akort
mkdir -p "$dir"

if [ "${AKORT_TLS:-0}" = "1" ]; then
  for file in server.crt server.key; do
    if [ ! -s "/etc/nginx/tls/$file" ]; then
      echo "[akort] TLS acik ama /etc/nginx/tls/$file yok. Sunucuda: make certs" >&2
      exit 1
    fi
  done
  port="${AKORT_WEB_TLS_PORT:-443}"
  suffix=""
  [ "$port" = "443" ] || suffix=":$port"
  # 80 yalnizca yonlendirir; saglik denetimi HTTP'de kalir.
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
  # HSTS yalnizca HTTPS'te anlamlidir; baslik dosyasiyla her yere gider.
  # Deger default.conf'taki map'ten gelir: localhost'a verilmez (tarayici onu
  # butun portlar icin HTTPS'e zorlar ve yerel araclari kirardi).
  for headers in security-headers.conf docs-headers.conf; do
    echo 'add_header Strict-Transport-Security $akort_hsts always;' \
      >> "$dir/$headers"
  done
  cp /etc/nginx/akort-tls/tls-servers.conf "$dir/tls-servers.conf"
  echo "[akort] HTTPS acik (arayuz :443 -> host $port, S3 :9443)"
else
  printf 'include %s/app.conf;\n' "$dir" > "$dir/http-mode.conf"
  : > "$dir/tls-servers.conf"
  echo "[akort] HTTP kipi (TLS kapali)"
fi
