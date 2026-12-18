#!/usr/bin/env bash
#
# TLS certificates for the office network (make certs). With AKORT_TLS=1,
# ./run.sh calls it on every start; it regenerates nothing unless needed.
#
#   scripts/make_certs.sh                Creates the CA if missing. Recreates the server
#                                        certificate if missing, if it expires in less than
#                                        30 days, or if it does not cover the server name
#                                        (AKORT_PUBLIC_HOST).
#   scripts/make_certs.sh --host name    extra name or IP (can be given more than once)
#   scripts/make_certs.sh --renew        renew the server certificate now (same CA)
#   scripts/make_certs.sh --new-ca       also recreate the CA: the new ca.crt must be
#                                        added to team computers again
#   scripts/make_certs.sh --check        check only; exit 1 if action is needed
#
# Directory (AKORT_TLS_DIR, default volumes/tls):
#   names.txt           names added with --host (kept on renewal)
#   ca/ca.crt           internal CA. Added ONCE as trusted on team computers
#                       (docs/install.md, "TLS").
#   ca/ca.key           CA key: never leaves the server, never mounted into a container.
#   server/server.crt   server certificate + CA (chain); mounted read-only into nginx.
#   server/server.key
#
# The CA can only sign certificates for this install's names and private IP
# blocks (nameConstraints). Even if its key leaks, it cannot issue a
# certificate that the team's browsers accept for another site.
#
# Your organisation's own certificate: put it at server/server.crt (with the
# chain) and server/server.key. The script does NOT touch a certificate this CA
# did not sign; it only checks its expiry and names.

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ENV_FILE="${AKORT_ENV_FILE:-$ROOT/.env}"

env_value() {
  [[ -f "$ENV_FILE" ]] || return 0
  local line
  line="$(grep -E "^$1=" "$ENV_FILE" | tail -n 1 || true)"
  printf '%s' "${line#*=}"
}

EXTRA_HOSTS=()
RENEW=0
NEW_CA=0
CHECK=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --host) EXTRA_HOSTS+=("${2:?--host bir ad ister}"); shift ;;
    --renew) RENEW=1 ;;
    --new-ca) NEW_CA=1; RENEW=1 ;;
    --check) CHECK=1 ;;
    -h|--help) sed -n '3,31p' "$0" | sed -e 's/^# //' -e 's/^#$//'; exit 0 ;;
    *) echo "Unknown option: $1 (help: --help)" >&2; exit 2 ;;
  esac
  shift
done

command -v openssl >/dev/null 2>&1 || { echo "openssl not found." >&2; exit 1; }

TLS_DIR="${AKORT_TLS_DIR:-$(env_value AKORT_TLS_DIR)}"
TLS_DIR="${TLS_DIR:-$ROOT/volumes/tls}"
CA_DIR="$TLS_DIR/ca"
SERVER_DIR="$TLS_DIR/server"
CA_CRT="$CA_DIR/ca.crt"
CA_KEY="$CA_DIR/ca.key"
SERVER_CRT="$SERVER_DIR/server.crt"
SERVER_KEY="$SERVER_DIR/server.key"

PUBLIC_HOST="$(env_value AKORT_PUBLIC_HOST)"
PUBLIC_HOST="${PUBLIC_HOST:-localhost}"

# Apple and browsers accept server certificates of at most 825 days from private CAs.
SERVER_DAYS=825
CA_DAYS=3650
RENEW_BEFORE_DAYS=30

is_ip() { [[ "$1" =~ ^[0-9]+\.[0-9]+\.[0-9]+\.[0-9]+$ ]]; }
is_dns() { [[ "$1" =~ ^[A-Za-z0-9]([A-Za-z0-9.-]*[A-Za-z0-9])?$ ]]; }

# Office network, VPN (CGNAT/Tailscale), Docker and local blocks.
PRIVATE_BLOCKS="10.0.0.0/255.0.0.0 172.16.0.0/255.240.0.0 192.168.0.0/255.255.0.0 100.64.0.0/255.192.0.0 127.0.0.0/255.0.0.0"
is_private_ip() {
  local a b rest
  IFS=. read -r a b rest <<<"$1"
  [[ "$a" == 10 || "$a" == 127 ]] && return 0
  [[ "$a" == 172 && "$b" -ge 16 && "$b" -le 31 ]] && return 0
  [[ "$a" == 192 && "$b" == 168 ]] && return 0
  [[ "$a" == 100 && "$b" -ge 64 && "$b" -le 127 ]] && return 0
  return 1
}

# Names given with --host are stored: later renewals (./run.sh) do not drop them.
NAMES_FILE="$TLS_DIR/names.txt"

# Names the certificate MUST cover: the name the team types in the browser, and the
# ones given with --host before and now.
required_names() {
  printf '%s\n' "$PUBLIC_HOST" localhost 127.0.0.1
  [[ -f "$NAMES_FILE" ]] && cat "$NAMES_FILE"
  local name
  for name in ${EXTRA_HOSTS[@]+"${EXTRA_HOSTS[@]}"}; do printf '%s\n' "$name"; done
}

# The machine's own names and private IPv4 addresses (for those connecting by IP over VPN).
detected_names() {
  hostname 2>/dev/null || true
  hostname -f 2>/dev/null || true
  local ip
  {
    if command -v ip >/dev/null 2>&1; then
      ip -4 -o addr show scope global 2>/dev/null | awk '{print $4}' | cut -d/ -f1
    else
      ifconfig 2>/dev/null | awk '/inet / && $2 != "127.0.0.1" {print $2}'
    fi
  } | while IFS= read -r ip; do is_private_ip "$ip" && printf '%s\n' "$ip"; done
}

unique() { awk 'NF && !seen[tolower($0)]++'; }

# Names the CA allows (written to ca/permitted.txt together with the CA).
PERMITTED_FILE="$CA_DIR/permitted.txt"
permits() {
  local name="$1" line
  [[ -f "$PERMITTED_FILE" ]] || return 0   # unrestricted (old or external CA)
  name="$(printf '%s' "$name" | tr 'A-Z' 'a-z')"
  if is_ip "$name"; then
    is_private_ip "$name" && return 0
    grep -qxF "IP:$name" "$PERMITTED_FILE"
    return
  fi
  while IFS= read -r line; do
    [[ "$line" == DNS:* ]] || continue
    line="${line#DNS:}"
    [[ "$name" == "$line" || "$name" == *".$line" ]] && return 0
  done < "$PERMITTED_FILE"
  return 1
}

# Names that go into the certificate. Stops if a required name is invalid or the
# CA does not cover it; names found on the machine are dropped silently.
SAN_NAMES=()
collect_names() {
  local name
  while IFS= read -r name; do
    if ! is_ip "$name" && ! is_dns "$name"; then
      echo "Invalid server name: '$name'" >&2; exit 2
    fi
    if [[ "$NEW_CA" == 0 && -s "$CA_CRT" ]] && ! permits "$name"; then
      echo "The existing CA cannot sign '$name' (name constraint). For a new name:" >&2
      echo "  scripts/make_certs.sh --new-ca   (the new ca.crt must be added to team computers)" >&2
      exit 1
    fi
    SAN_NAMES+=("$name")
  done < <(required_names | unique)
  while IFS= read -r name; do
    is_ip "$name" || is_dns "$name" || continue
    if [[ "$NEW_CA" == 0 && -s "$CA_CRT" ]] && ! permits "$name"; then continue; fi
    SAN_NAMES+=("$name")
  done < <(detected_names | unique)
  SAN_NAMES=($(printf '%s\n' "${SAN_NAMES[@]}" | unique))
}

san_list() {
  local name dns=0 ip=0
  for name in "${SAN_NAMES[@]}"; do
    if is_ip "$name"; then
      ip=$((ip + 1)); printf 'IP.%s = %s\n' "$ip" "$name"
    else
      dns=$((dns + 1)); printf 'DNS.%s = %s\n' "$dns" "$name"
    fi
  done
}

# Names the CA may sign: this install's DNS names (with their subdomains),
# private IP blocks and explicitly given non-private IPs.
write_permitted() {
  local name
  : > "$PERMITTED_FILE"
  for name in "${SAN_NAMES[@]}"; do
    if is_ip "$name"; then
      is_private_ip "$name" || printf 'IP:%s\n' "$name" >> "$PERMITTED_FILE"
    else
      printf 'DNS:%s\n' "$(printf '%s' "$name" | tr 'A-Z' 'a-z')" >> "$PERMITTED_FILE"
    fi
  done
  chmod 644 "$PERMITTED_FILE"
}

name_constraints() {
  local line block n=0 i=0
  while IFS= read -r line; do
    case "$line" in
      DNS:*) n=$((n + 1)); printf 'permitted;DNS.%s = %s\n' "$n" "${line#DNS:}" ;;
      IP:*) i=$((i + 1)); printf 'permitted;IP.%s = %s/255.255.255.255\n' "$i" "${line#IP:}" ;;
    esac
  done < "$PERMITTED_FILE"
  for block in $PRIVATE_BLOCKS; do
    i=$((i + 1)); printf 'permitted;IP.%s = %s\n' "$i" "$block"
  done
}

cert_names() {
  openssl x509 -in "$1" -noout -text 2>/dev/null \
    | awk '/Subject Alternative Name/ {getline; print}' \
    | tr ',' '\n' | sed -E 's/^ *(DNS|IP Address)://; s/ +$//'
}

covers_required_names() {
  local names name
  names="$(cert_names "$1" | tr 'A-Z' 'a-z')"
  while IFS= read -r name; do
    name="$(printf '%s' "$name" | tr 'A-Z' 'a-z')"
    grep -qxF "$name" <<<"$names" || { echo "$name"; return 1; }
  done < <(required_names)
}

issued_by_our_ca() {
  [[ -f "$CA_CRT" ]] && openssl verify -CAfile "$CA_CRT" "$1" >/dev/null 2>&1
}

expiry() { openssl x509 -in "$1" -noout -enddate | cut -d= -f2; }

fingerprint() {
  openssl x509 -in "$1" -noout -fingerprint -sha256 | cut -d= -f2
}

# --- Check ------------------------------------------------------------------

reason=""
if [[ "$NEW_CA" == 1 ]]; then
  reason="--new-ca"
elif [[ ! -s "$SERVER_CRT" || ! -s "$SERVER_KEY" ]]; then
  reason="no server certificate"
elif [[ "$RENEW" == 1 ]]; then
  reason="--renew"
elif ! openssl x509 -in "$SERVER_CRT" -noout -checkend $((RENEW_BEFORE_DAYS * 86400)) >/dev/null; then
  reason="the certificate expires in less than $RENEW_BEFORE_DAYS days ($(expiry "$SERVER_CRT"))"
elif missing="$(covers_required_names "$SERVER_CRT")"; then
  :
else
  reason="the certificate does not cover '$missing'"
fi

if [[ -z "$reason" ]]; then
  echo "TLS certificate is valid: $(expiry "$SERVER_CRT")"
  exit 0
fi

# The organisation's own certificate is not touched.
if [[ -s "$SERVER_CRT" && "$NEW_CA" == 0 ]] && ! issued_by_our_ca "$SERVER_CRT"; then
  echo "WARNING: $SERVER_CRT was not signed by this install's CA (your organisation's" >&2
  echo "  own certificate). Not touched; renew it and put it at the same path. Reason: $reason" >&2
  exit 1
fi

if [[ "$CHECK" == 1 ]]; then
  echo "The TLS certificate needs renewal: $reason" >&2
  exit 1
fi

# --- Generation -------------------------------------------------------------

umask 077
mkdir -p "$CA_DIR" "$SERVER_DIR"
chmod 700 "$CA_DIR"
chmod 755 "$TLS_DIR" "$SERVER_DIR"
WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT

# openssl's normal output is hidden; it is shown on error.
quiet() { "$@" 2>"$WORK/err" || { cat "$WORK/err" >&2; exit 1; }; }
new_key() { quiet openssl ecparam -name prime256v1 -genkey -noout -out "$1"; }

[[ "$NEW_CA" == 1 || ! -s "$CA_CRT" || ! -s "$CA_KEY" ]] && CREATE_CA=1 || CREATE_CA=0
[[ "$CREATE_CA" == 1 ]] && NEW_CA=1
collect_names

if [[ "$CREATE_CA" == 1 ]]; then
  write_permitted
  cat > "$WORK/ca.cnf" <<EOF
[req]
distinguished_name = dn
prompt = no
x509_extensions = v3_ca
[dn]
CN = Akort Ofis CA ($PUBLIC_HOST, $(date +%Y-%m-%d))
O = Akort
[v3_ca]
basicConstraints = critical, CA:TRUE, pathlen:0
keyUsage = critical, keyCertSign, cRLSign
subjectKeyIdentifier = hash
nameConstraints = critical, @permitted
[permitted]
$(name_constraints)
EOF
  new_key "$WORK/ca.key"
  quiet openssl req -x509 -new -sha256 -days "$CA_DAYS" -config "$WORK/ca.cnf" \
    -key "$WORK/ca.key" -out "$WORK/ca.crt"
  mv "$WORK/ca.key" "$CA_KEY"
  mv "$WORK/ca.crt" "$CA_CRT"
  chmod 600 "$CA_KEY"
  chmod 644 "$CA_CRT"
  echo "Internal CA created: $CA_CRT"
  echo "  Add it as trusted on team computers (docs/install.md, \"TLS\")."
fi

cat > "$WORK/server.cnf" <<EOF
[req]
distinguished_name = dn
prompt = no
[dn]
CN = $PUBLIC_HOST
O = Akort
EOF
cat > "$WORK/server.ext" <<EOF
basicConstraints = critical, CA:FALSE
keyUsage = critical, digitalSignature
extendedKeyUsage = serverAuth
subjectKeyIdentifier = hash
authorityKeyIdentifier = keyid
subjectAltName = @san
[san]
$(san_list)
EOF
new_key "$WORK/server.key"
quiet openssl req -new -sha256 -config "$WORK/server.cnf" -key "$WORK/server.key" \
  -out "$WORK/server.csr"
# `x509 -req -extfile`: LibreSSL on macOS does not know `req -copy_extensions`.
quiet openssl x509 -req -sha256 -days "$SERVER_DAYS" -in "$WORK/server.csr" \
  -CA "$CA_CRT" -CAkey "$CA_KEY" -set_serial "0x$(openssl rand -hex 16)" \
  -extfile "$WORK/server.ext" -out "$WORK/server.leaf.crt"

# Full verification including the name constraint: the check the browser will do.
quiet openssl verify -CAfile "$CA_CRT" "$WORK/server.leaf.crt" >/dev/null

# Chain: the browser already knows the CA; it is added for curl and older clients.
cat "$WORK/server.leaf.crt" "$CA_CRT" > "$WORK/server.crt"
mv "$WORK/server.key" "$SERVER_KEY"
mv "$WORK/server.crt" "$SERVER_CRT"
chmod 600 "$SERVER_KEY"
chmod 644 "$SERVER_CRT"

for name in ${EXTRA_HOSTS[@]+"${EXTRA_HOSTS[@]}"}; do
  grep -qxiF "$name" "$NAMES_FILE" 2>/dev/null || printf '%s\n' "$name" >> "$NAMES_FILE"
done
[[ -f "$NAMES_FILE" ]] && chmod 644 "$NAMES_FILE"

echo "Server certificate created ($reason): $SERVER_CRT"
echo "  Names: $(cert_names "$SERVER_CRT" | paste -sd ' ' -)"
echo "  Valid until: $(expiry "$SERVER_CRT")"
echo "  CA fingerprint (SHA-256): $(fingerprint "$CA_CRT")"
