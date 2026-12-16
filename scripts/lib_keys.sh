# shellcheck shell=bash
# Yedek manifestindeki anahtar parmak izleri. Anahtarlarin kendisi yedege
# YAZILMAZ (docs/backup.md); geri yukleme dogru anahtarin .env'de
# olup olmadigini parmak iziyle anlar. backup.sh ve restore.sh kaynak alir.

key_fingerprint() {
  printf 'akort-backup-key-check:%s' "$1" | shasum -a 256 | cut -c1-16
}

# Ad degisikliginden (DaVinci -> Akort) once alinan yedeklerin manifestindeki iz.
legacy_key_fingerprint() {
  printf 'davinci-backup-key-check:%s' "$1" | shasum -a 256 | cut -c1-16
}

# Saklanan sirlari (HF token'lari, webhook sirlari, MFA) sifreleyen anahtar:
# anahtar ayrimindan sonra ENCRYPTION_KEY, verilmemisse SECRET_KEY
# (backend/app/core/crypto.encryption_masters ile ayni kural).
encryption_master() {
  printf '%s' "${ENCRYPTION_KEY:-${SECRET_KEY:-}}"
}

# Yedekteki sirlar bu .env ile cozulebilir mi (0: evet)?
#   $1: manifestteki encryption_key_fingerprint (anahtar ayrimindan once
#       alinan yedekte yoktur)
#   $2: manifestteki secret_key_fingerprint (eski yedeklerde sifreleyen anahtar)
# Platform sirlari ENCRYPTION_KEY, ENCRYPTION_KEY_PREVIOUS ve SECRET_KEY ile
# dener; bunlardan biri yedegi alan anahtarsa sirlar cozulur. Iz, yeni ya da
# eski (DaVinci donemi) etiketle hesaplanmis olabilir.
backup_keys_match() {
  local want="${1:-$2}" candidate
  for candidate in "${ENCRYPTION_KEY:-}" "${ENCRYPTION_KEY_PREVIOUS:-}" "${SECRET_KEY:-}"; do
    [[ -n "$candidate" ]] || continue
    if [[ "$(key_fingerprint "$candidate")" == "$want" \
      || "$(legacy_key_fingerprint "$candidate")" == "$want" ]]; then
      return 0
    fi
  done
  return 1
}
