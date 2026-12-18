# shellcheck shell=bash
# Key fingerprints in the backup manifest. The keys themselves are NOT written
# to the backup (docs/backup.md); restore uses the fingerprint to tell
# whether the right key is in .env. Sourced by backup.sh and restore.sh.

key_fingerprint() {
  printf 'akort-backup-key-check:%s' "$1" | shasum -a 256 | cut -c1-16
}

# Fingerprint in the manifest of backups taken before the rename (DaVinci -> Akort).
legacy_key_fingerprint() {
  printf 'davinci-backup-key-check:%s' "$1" | shasum -a 256 | cut -c1-16
}

# The key that encrypts stored secrets (HF tokens, webhook secrets, MFA):
# ENCRYPTION_KEY after the key split, SECRET_KEY if it is not set
# (same rule as backend/app/core/crypto.encryption_masters).
encryption_master() {
  printf '%s' "${ENCRYPTION_KEY:-${SECRET_KEY:-}}"
}

# Can the secrets in the backup be decrypted with this .env (0: yes)?
#   $1: encryption_key_fingerprint from the manifest (missing in backups taken
#       before the key split)
#   $2: secret_key_fingerprint from the manifest (the encrypting key in old backups)
# The platform tries secrets with ENCRYPTION_KEY, ENCRYPTION_KEY_PREVIOUS and
# SECRET_KEY; if one of them is the key the backup was taken with, the secrets
# decrypt. The fingerprint may be computed with the new or the old (DaVinci era)
# label.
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
