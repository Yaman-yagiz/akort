# ADR-0010: User tokens are entered in the interface and stored encrypted

[Türkçe](0010-encrypted-user-secrets.tr.md)

**Status:** Accepted · **Date:** 2026-09

## Context

At first the Hugging Face token came only from the `HF_TOKEN` environment variable. That
is right for operational secrets such as the database password or `SECRET_KEY`, but the
HF token is a different kind of secret:

- It belongs to a user, not to the deployment. A person owns it, rotates it and revokes
  it.
- It does not exist at install time. It is needed the first time someone wants a gated
  model.
- Written to `.env`, it shows up in the container environment, in `docker inspect` output
  and in an accidental `git add -f`.

So no token ships with an install: a user enters it in the interface, and Akort stores it.

## Decision

The `secret_references` table has two providers:

- `env`: the secret lives only in an environment variable; the row is only a reference.
- `managed`: the secret was entered in the interface and is stored encrypted in the
  `ciphertext` field.

Encryption uses Fernet (AES-128-CBC with HMAC-SHA256) and a key derived from `SECRET_KEY`
with HKDF-SHA256. Fernet was chosen because handling nonces and IVs by hand is a risk the
project does not need to take. The derivation uses its own `info` label, so the key does
not share bytes with the JWT signing key.

The value cannot be read back. The API returns only whether it is set, its source, when
and by whom it was changed, and a masked hint (`••••••••mnop`). Not even an administrator
can get the token back through the interface.

Write access belongs to `admin`. `researcher` and `viewer` can read the status too;
otherwise they could not see why a gated model is not available to them. Since
[ADR-0017](0017-rbac.md), changing a secret needs the `credentials:manage` permission, and
every signed-in user can read the status.

An allowlist limits which secrets the interface can manage. `SECRET_KEY` and the
PostgreSQL and MinIO passwords are not on it and cannot be changed through the API.

## Consequences

- Order of precedence: the value entered in the interface, then the `HF_TOKEN`
  environment variable, then none. The environment variable stays as a deliberate
  fallback (CI, headless installs) and is empty by default.
- If `SECRET_KEY` changes, the stored secrets can no longer be decrypted.
  `decrypt_secret` then returns `None`, the application keeps running, and the user is
  asked to enter the token again.
- The audit log records only the masked hint. This was checked on a running install: the
  plain text appears neither in `secret_references` nor in `audit_logs`.
- When the token changes, the cached preflight result for gated models and the tokenizer
  cache are invalidated.
