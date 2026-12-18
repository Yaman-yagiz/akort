# ADR-0010: User tokens are entered in the interface and stored encrypted

**Status:** Accepted · **Date:** 2026-09

## Context

At first the Hugging Face token was read only from the `HF_TOKEN` environment variable.
That is the right approach for operational secrets (the database password,
`SECRET_KEY`), but the HF token is something different:

- It is a **user** secret, not a deployment secret. It belongs to a person, it is
  rotated, it is revoked.
- It does not exist yet at install time; it comes up when the user needs a gated model.
- Writing it to the `.env` file exposes it to the container environment list, to
  `docker inspect` output and to an accidental `git add -f`.

The user's request was clear: the token should not come built in; it should be entered
in the interface and stored.

## Decision

Two providers were defined in the `secret_references` table:

- `env` — the secret is only in an environment variable; the row is just a reference.
- `managed` — the secret was entered in the interface and is kept **encrypted** in the
  `ciphertext` field.

Encryption uses Fernet (AES-128-CBC + HMAC-SHA256) with a key derived from `SECRET_KEY`
with HKDF-SHA256. Fernet was chosen because writing nonce/IV handling by hand is a
needless risk for this project. A separate `info` label is used in the derivation, so the
same bytes are not shared with the JWT signature.

**The value cannot be read back.** The API returns only this: whether it is set, its
source, when and by whom it was changed, and a masked hint (`••••••••mnop`). Even an
administrator cannot get the token back from the interface.

Write access belongs to `admin`; `researcher` and `viewer` can also read the status —
otherwise they could not see why they cannot select a gated model.

The secrets that can be managed from the interface are limited by an **allowlist**.
`SECRET_KEY` and the PostgreSQL and MinIO passwords are **not** on this list and cannot
be changed through the API.

## Consequences

- Order of precedence: the value entered in the interface → the `HF_TOKEN` environment
  variable → none. The environment variable stays as a deliberate fallback (CI, headless
  installs) and is empty by default.
- If `SECRET_KEY` changes, the existing encrypted secrets cannot be decrypted. In that
  case `decrypt_secret` returns `None`, the application does not crash, and the user is
  directed to enter the token again.
- Only the masked hint is written to the audit log; the value does not appear in the
  audit table either. Verified on the live system: the plain text is found neither in
  `secret_references` nor in `audit_logs`.
- When the token changes, the preflight result for gated models and the tokenizer cache
  are invalidated.
