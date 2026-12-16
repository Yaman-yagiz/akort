#!/usr/bin/env bash
#
# .env'i kurulum profiline gore hazirlar (make env ve ./run.sh cagirir).
#
#   scripts/init_env.sh                       profil makineden cikarilir
#   scripts/init_env.sh --profile spark       profili acikca sec (spark|nvidia|mac|demo)
#   scripts/init_env.sh --lan [--host ad]     ofis agina ac (web + S3 API); ENVIRONMENT=prod
#   scripts/init_env.sh --local               yalnizca bu makine
#   scripts/init_env.sh --tls | --no-tls      HTTPS (443) + S3 vekili (9443) ac / kapat
#
# TLS: ag icine acik ilk kurulumda varsayilan olarak ACIK (kurum ici CA,
# scripts/make_certs.sh). Yerel kurulumda kapali; --tls ile acilabilir.
#
# Ilk kurulumda (.env yoksa):
#   - SECRET_KEY, Postgres/MinIO/Grafana parolalari ve ilk admin parolasi
#     RASTGELE uretilir; admin parolasi bir kez yazdirilir.
#   - Profil, hesaplama saglayicisi ve demo hesap ayari profile gore yazilir.
#   - spark profili ofis sunucusu kabul edilir: varsayilan olarak ag icine acilir.
# .env varsa: SIRLARA DOKUNULMAZ (veritabani mevcut parolayla kuruldu). Yalnizca
# acikca istenen profil / ag ayari guncellenir ve eksik DOCKER_GID eklenir.

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ENV_FILE="${AKORT_ENV_FILE:-$ROOT/.env}"
EXAMPLE="$ROOT/.env.example"
# Yerel modellerin varsayilan dizini .env'in yanindaki volumes/ altinda (mutlak).
MODELS_DEFAULT="$(cd "$(dirname "$ENV_FILE")" && pwd)/volumes/models"

PROFILE=""
EXPOSURE=""   # lan | local | "" (degistirme)
HOST=""
TLS=""        # 1 | 0 | "" (degistirme; ilk kurulumda aga acik = 1)

while [[ $# -gt 0 ]]; do
  case "$1" in
    --profile) PROFILE="${2:-}"; shift ;;
    --lan) EXPOSURE="lan" ;;
    --local) EXPOSURE="local" ;;
    --host) HOST="${2:-}"; EXPOSURE="lan"; shift ;;
    --tls) TLS=1 ;;
    --no-tls) TLS=0 ;;
    -h|--help) sed -n '2,21p' "$0"; exit 0 ;;
    *) echo "Unknown option: $1 (help: --help)" >&2; exit 2 ;;
  esac
  shift
done

case "$PROFILE" in
  ""|spark|nvidia|mac|demo) ;;
  *) echo "Unknown profile: '$PROFILE'. Choices: spark nvidia mac demo" >&2; exit 2 ;;
esac

random_secret() {
  if command -v openssl >/dev/null 2>&1; then
    openssl rand -hex "${1:-32}"
  else
    head -c "${1:-32}" /dev/urandom | od -An -tx1 | tr -d ' \n'
  fi
}

# KEY=VALUE yazar: ilk tanimi yerinde degistirir, sonraki kopyalari siler (eski
# `make env` SECRET_KEY'i sona EKLIYORDU; iki tanimda sonuncusu gecerlidir ve ilkini
# degistirmek etkisiz kalirdi). Tanim yoksa sona ekler.
set_env() {
  python3 - "$ENV_FILE" "$1" "$2" <<'PY'
import re
import sys

path, key, value = sys.argv[1:4]
with open(path, encoding="utf-8") as handle:
    lines = handle.read().splitlines()
pattern = re.compile(rf"^{re.escape(key)}=")
result, written = [], False
for line in lines:
    if pattern.match(line):
        if not written:
            result.append(f"{key}={value}")
            written = True
        continue
    result.append(line)
if not written:
    result.append(f"{key}={value}")
with open(path, "w", encoding="utf-8") as handle:
    handle.write("\n".join(result) + "\n")
PY
}

get_env() {
  [[ -f "$ENV_FILE" ]] || return 0
  local line
  line="$(grep -E "^$1=" "$ENV_FILE" | tail -n 1 || true)"
  printf '%s' "${line#*=}"
}

default_host() {
  local name
  name="$(hostname -f 2>/dev/null || hostname 2>/dev/null || true)"
  if [[ -n "$name" && "$name" != localhost* ]]; then
    printf '%s' "$name"
    return
  fi
  # Ad cozulemiyorsa ilk yerel olmayan IPv4 adresi.
  if command -v ip >/dev/null 2>&1; then
    ip -4 -o addr show scope global 2>/dev/null | awk '{print $4}' | cut -d/ -f1 | head -n 1
  else
    ifconfig 2>/dev/null | awk '/inet / && $2 != "127.0.0.1" {print $2; exit}'
  fi
}

provider_for() {
  case "$1" in
    spark|nvidia) echo local-docker ;;
    mac) echo local-process ;;
    demo) echo mock ;;
  esac
}

# Adresin portu: semanin varsayilani (80/443) ise yazilmaz.
with_port() {
  local scheme="$1" host="$2" port="$3"
  if [[ ( "$scheme" == https && "$port" == 443 ) || ( "$scheme" == http && "$port" == 80 ) ]]; then
    printf '%s://%s' "$scheme" "$host"
  else
    printf '%s://%s:%s' "$scheme" "$host" "$port"
  fi
}

apply_exposure() {
  local web_port minio_port tls web_tls_port s3_tls_port web_url s3_url
  web_port="$(get_env WEB_PORT)"; web_port="${web_port:-8080}"
  minio_port="$(get_env MINIO_PORT)"; minio_port="${minio_port:-9000}"
  tls="$(get_env AKORT_TLS)"
  web_tls_port="$(get_env WEB_TLS_PORT)"; web_tls_port="${web_tls_port:-443}"
  s3_tls_port="$(get_env S3_TLS_PORT)"; s3_tls_port="${s3_tls_port:-9443}"
  if [[ "$1" == lan ]]; then
    if [[ -z "$HOST" && "$(get_env AKORT_PUBLIC_HOST)" != localhost ]]; then
      HOST="$(get_env AKORT_PUBLIC_HOST)"
    fi
    [[ -n "$HOST" ]] || HOST="$(default_host)"
    [[ -n "$HOST" ]] || { echo "Could not find the server name; pass --host <name-or-ip>." >&2; exit 2; }
    set_env AKORT_LAN_BIND 0.0.0.0
    set_env SEED_DEMO_USERS false
    set_env ENVIRONMENT prod
  else
    HOST=localhost
    set_env AKORT_LAN_BIND 127.0.0.1
  fi
  set_env AKORT_PUBLIC_HOST "$HOST"
  if [[ "$tls" == 1 ]]; then
    # Tarayici S3'e web konteynerindeki HTTPS vekiliyle ulasir; MinIO'nun
    # duz HTTP portu yalnizca bu makineye (host worker, yedekleme) acik kalir.
    web_url="$(with_port https "$HOST" "$web_tls_port")"
    s3_url="$(with_port https "$HOST" "$s3_tls_port")"
    set_env AKORT_S3_BIND 127.0.0.1
  else
    web_url="$(with_port http "$HOST" "$web_port")"
    s3_url="$(with_port http "$HOST" "$minio_port")"
    [[ "$1" == lan ]] && set_env AKORT_S3_BIND 0.0.0.0 || set_env AKORT_S3_BIND 127.0.0.1
  fi
  # Tarayici dosyalari imzali adresle dogrudan S3'ten indirir/yukler.
  set_env S3_PUBLIC_ENDPOINT "$s3_url"
  if [[ "$1" == lan ]]; then
    set_env CORS_ORIGINS "$web_url"
  else
    set_env CORS_ORIGINS "http://localhost:5173,$web_url"
  fi
}

# Var olan .env'in ag ayari (TLS acilip kapaninca adresler yeniden yazilir).
current_exposure() {
  [[ "$(get_env AKORT_LAN_BIND)" == 127.0.0.1 || -z "$(get_env AKORT_LAN_BIND)" ]] \
    && echo local || echo lan
}

FRESH=0
if [[ ! -f "$ENV_FILE" ]]; then
  FRESH=1
  cp "$EXAMPLE" "$ENV_FILE"
  chmod 600 "$ENV_FILE"
  [[ -n "$PROFILE" ]] || PROFILE="$("$ROOT/scripts/compose.sh" --detect-profile)"
  ADMIN_PASSWORD="$(random_secret 12)"
  set_env SECRET_KEY "$(random_secret 32)"
  set_env ENCRYPTION_KEY "$(random_secret 32)"
  set_env POSTGRES_PASSWORD "$(random_secret 24)"
  set_env MINIO_ROOT_PASSWORD "$(random_secret 24)"
  set_env GRAFANA_PASSWORD "$(random_secret 16)"
  set_env REDIS_PASSWORD "$(random_secret 24)"
  set_env HOST_AGENT_TOKEN "$(random_secret 24)"
  set_env ALERT_WEBHOOK_TOKEN "$(random_secret 24)"
  set_env SEED_ADMIN_PASSWORD "$ADMIN_PASSWORD"
  set_env LOCAL_MODELS_DIR "$MODELS_DEFAULT"
  set_env AKORT_PROFILE "$PROFILE"
  set_env COMPUTE_PROVIDER "$(provider_for "$PROFILE")"
  case "$PROFILE" in
    # Yerel gelistirme: bilinen parolali demo hesaplar isinize yarar ve
    # disari acik degildir.
    mac|demo) set_env SEED_DEMO_USERS true ;;
    *) set_env SEED_DEMO_USERS false ;;
  esac
  if [[ -z "$EXPOSURE" ]]; then
    # Ofisteki Spark bir sunucudur; diger profiller varsayilan olarak yerel.
    [[ "$PROFILE" == spark ]] && EXPOSURE=lan || EXPOSURE=local
  fi
  # Ag icine acik kurulumda oturum belirtecleri ve parolalar ofis aginda
  # sifreli tasinir: TLS varsayilan olarak acik.
  [[ -n "$TLS" ]] || { [[ "$EXPOSURE" == lan ]] && TLS=1 || TLS=0; }
  set_env AKORT_TLS "$TLS"
  apply_exposure "$EXPOSURE"
  echo ".env created (profile: $PROFILE; secrets generated at random)."
else
  if [[ -n "$PROFILE" && "$(get_env AKORT_PROFILE)" != "$PROFILE" ]]; then
    set_env AKORT_PROFILE "$PROFILE"
    set_env COMPUTE_PROVIDER "$(provider_for "$PROFILE")"
    echo "Profile saved as '$PROFILE' (COMPUTE_PROVIDER=$(provider_for "$PROFILE"))."
  fi
  if [[ -n "$TLS" && "$(get_env AKORT_TLS)" != "$TLS" ]]; then
    set_env AKORT_TLS "$TLS"
    [[ -n "$EXPOSURE" ]] || { EXPOSURE="$(current_exposure)"; HOST="$(get_env AKORT_PUBLIC_HOST)"; }
    [[ "$TLS" == 1 ]] && echo "TLS turned on (HTTPS)." || echo "TLS turned off (HTTP)."
  fi
  if [[ -n "$EXPOSURE" ]]; then
    apply_exposure "$EXPOSURE"
    echo "Network setting updated: $EXPOSURE ($(get_env CORS_ORIGINS | awk -F, '{print $NF}'))."
  fi
fi

if [[ "$FRESH" == 0 ]]; then
  # .env.example'a sonradan eklenen degiskenler mevcut .env'e tasinir
  # (ornekteki varsayilanlariyla; sirlara dokunulmaz).
  added=0
  while IFS= read -r line; do
    [[ "$line" =~ ^[A-Z_][A-Z0-9_]*= ]] || continue
    key="${line%%=*}"
    if ! grep -qE "^${key}=" "$ENV_FILE"; then
      printf '%s\n' "$line" >> "$ENV_FILE"
      echo "new setting added: ${key}"
      added=$((added + 1))
      # Yerel model dizini ilk geldiginde depodaki varsayilan yolu alir; elle
      # bosaltilmis (kapatilmis) bir ayara sonradan dokunulmaz.
      if [[ "$key" == LOCAL_MODELS_DIR ]]; then
        set_env LOCAL_MODELS_DIR "$MODELS_DEFAULT"
        echo "  LOCAL_MODELS_DIR=$MODELS_DEFAULT (local models and uploads)"
      fi
    fi
  done < "$EXAMPLE"
  # Elle duzenlenmis .env'de SECRET_KEY bos kalmis olabilir: sifreli saklanan
  # kimlik bilgileri bu anahtara bagli oldugu icin bos birakilamaz.
  if [[ -z "$(get_env SECRET_KEY)" ]]; then
    set_env SECRET_KEY "$(random_secret 32)"
    echo "SECRET_KEY was empty; a new key was generated."
  fi
  # Saklanan sirlarin ayri anahtari sonradan geldi. Eklemek guvenlidir: eski
  # kayitlar SECRET_KEY ile okunmaya devam eder; yeni kayitlar bu anahtarla
  # sifrelenir. Eskileri tasimak icin `make rotate-secrets`.
  if [[ -z "$(get_env ENCRYPTION_KEY)" ]]; then
    set_env ENCRYPTION_KEY "$(random_secret 32)"
    echo "ENCRYPTION_KEY generated (stored secrets no longer share the session key)."
    echo "  After the services restart, move the old records: make rotate-secrets"
  fi
  # Redis parolasi sonradan geldi. Veriye bagli degildir (Redis parolayi
  # acilista okur): var olan kuruluma da guvenle eklenir.
  if [[ -z "$(get_env REDIS_PASSWORD)" ]]; then
    set_env REDIS_PASSWORD "$(random_secret 24)"
    echo "REDIS_PASSWORD generated (the queue now needs a password)."
  fi
  # Alarm alicisinin token'i sonradan geldi (izleme profili, Alertmanager).
  if [[ -z "$(get_env ALERT_WEBHOOK_TOKEN)" ]]; then
    set_env ALERT_WEBHOOK_TOKEN "$(random_secret 24)"
    echo "ALERT_WEBHOOK_TOKEN generated (Alertmanager -> platform webhooks)."
  fi
  # Ag cikisi acik isler eskiden worker'in agina (Postgres, Redis) baglaniyordu.
  if [[ "$(get_env TRAINING_NETWORK)" == akort_internal ]]; then
    set_env TRAINING_NETWORK akort_egress
    echo "TRAINING_NETWORK akort_internal -> akort_egress (job containers cannot reach the database)."
  fi
fi

# macOS'ta 5000 portunu AirPlay Receiver tutar.
if [[ "$(uname -s)" == Darwin && "$(get_env MLFLOW_PORT)" == 5000 ]]; then
  set_env MLFLOW_PORT 5001
  echo "macOS: MLFLOW_PORT 5000 -> 5001 (AirPlay uses 5000)."
fi

# Linux'ta worker'lar Docker soketine soketin grubuyla erisir.
if [[ "$(uname -s)" == Linux && -S /var/run/docker.sock ]] \
    && ! grep -qE '^DOCKER_GID=[0-9]+$' "$ENV_FILE"; then
  set_env DOCKER_GID "$(stat -c %g /var/run/docker.sock)"
  echo "DOCKER_GID added (the Docker socket's group)."
fi

# Yerel model dizini compose'da `create_host_path: false` ile baglanir: yoksa
# servisler acilmaz. Kullanici (uid 1000 = API ve is konteyneri) yaratir.
models_dir="$(get_env LOCAL_MODELS_DIR)"
if [[ -n "$models_dir" && ! -d "$models_dir" ]]; then
  if mkdir -p "$models_dir" 2>/dev/null; then
    echo "Local model directory created: $models_dir"
  else
    echo "WARNING: could not create the local model directory: $models_dir (LOCAL_MODELS_DIR)." >&2
  fi
fi

# Ag icine acik kurulumda varsayilan sir kalmissa API zaten acilmaz
# (ENVIRONMENT=prod, app/core/config.py). Burada nedenini once soyleriz.
if [[ "$(get_env ENVIRONMENT)" == prod ]]; then
  weak=()
  for key in SECRET_KEY POSTGRES_PASSWORD MINIO_ROOT_PASSWORD SEED_ADMIN_PASSWORD REDIS_PASSWORD; do
    case "$(get_env "$key")" in
      ""|admin12345|mtp|mtp-minio|change-me-*|dev-only-*) weak+=("$key") ;;
    esac
  done
  if [[ ${#weak[@]} -gt 0 ]]; then
    echo "WARNING: default values on a LAN install: ${weak[*]}." >&2
    echo "  The existing database/MinIO were set up with these passwords; to change them see" >&2
    echo "  docs/install.md, 'Opening an existing install to the network'." >&2
  fi
fi

if [[ "$FRESH" == 1 ]]; then
  echo
  echo "First administrator: $(get_env SEED_ADMIN_EMAIL) / $ADMIN_PASSWORD"
  echo "(The password is also in .env as SEED_ADMIN_PASSWORD; change it in the web UI"
  echo " after the first sign-in.)"
fi
