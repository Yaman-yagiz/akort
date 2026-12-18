# ADR-0015: Two-step verification (TOTP) for local accounts

**Status:** Accepted · **Date:** 2026-10-02 · **Related:** [ADR-0013](0013-oidc-sso.md) (SSO)

## Context

As the platform is opened to the office network, the only factor of local password
accounts (especially the emergency administrator) is the password. `docs/security.md`
carried this as "MFA: None". In an organization that uses SSO, the identity provider runs
MFA (ADR-0013); but even with SSO on, the local administrator account remains, and that
account is the most valuable target.

## Decision

1. **TOTP (RFC 6238)**: HMAC-SHA1, 6 digits, 30 s. This is the default of all common
   authenticator apps; other values make some apps silently produce wrong codes. ±1 step
   is accepted for clock drift. The implementation, `app/core/totp.py`, is tested with
   the RFC's official test vectors; there is no external library.
2. **Recovery codes**: 10 codes, 10 characters (no confusable characters), single use.
   Only **keyed digests** (HMAC-SHA256 with a sub-key derived from `SECRET_KEY`) are
   stored; even if the database leaks, they cannot be tried offline. The codes are
   visible only in the response that generates them.
3. **The secret is encrypted**: the TOTP secret is encrypted with Fernet using an
   MFA-specific sub-key (`core/crypto`, `purpose`). It does not share a key with the
   organization tokens.
4. **Login has two steps, and the password alone does not open a session**: if the
   password is correct, a 5-minute intermediate token (`type=mfa`) is returned; it is not
   accepted as an access token. The session opens once the code or a recovery code is
   verified.
5. **The requirement is per role** (`MFA_REQUIRED_ROLES`: `admin`, `admin,researcher`,
   `*`). The default is empty (optional): existing installs are not locked out on
   update. A user in a required role without MFA who logs in with a password is taken to
   the setup screen **without a session being opened** (setup uses the same intermediate
   token, with `purpose=setup`). If the policy is turned on later, the refresh token of
   an old session is rejected. MFA cannot be turned off in a required role.
6. **Against brute force**: the same TOTP step is not accepted a second time;
   `MFA_MAX_FAILED_ATTEMPTS` (5) wrong codes in a row lock the second step for
   `MFA_LOCKOUT_MINUTES` (15). The counter is **written durably** on every failure (the
   session is rolled back because the request ends with an error; without a commit
   first, brute force would never be counted). Failures and the lock are written to the
   audit log (`auth.mfa_failed`, `auth.mfa_locked`).
7. **When MFA is turned on, other sessions are closed**: they were opened without MFA.
   The session that made the request continues with a new token.
8. **Turning it off** needs the password **and** a valid code. An **administrator
   reset** (device lost) is confirmed by typing the e-mail address; it closes all of the
   target's sessions and any pending second step. An administrator cannot remove their
   own MFA this way.
9. **SSO users are out of scope**: the identity provider runs MFA (Google 2-Step
   Verification, Entra conditional access...). The requirement is not applied to them.
10. **API tokens cannot manage MFA** (the `auth` tag is closed to tokens). Tokens are
    separate identities; tokens created before MFA was turned on keep working
    (revocation is in Settings).

## Considered and not chosen

- **WebAuthn / hardware key (passkey):** phishing-resistant and stronger; but the browser
  API needs a secure context (HTTPS) and a domain name (RP ID), and with an internal CA
  each machine needs its own setup. TOTP works in every environment. It can be added
  later as a second method.
- **E-mail/SMS code:** a dependency on a mail server or SMS gateway in the organization,
  and weak security (SIM swap). Not chosen.
- **The pyotp library:** instead of adding a dependency for a 40-line algorithm, our own
  implementation, tested with the RFC test vectors.

## Verification

- `tests/test_mfa.py`: RFC 6238 vectors, the window, reuse, recovery code format and
  digest, the policy matrix; with real Postgres/Redis: the password alone not opening a
  session, the intermediate token not being an access token, a code and a recovery code
  working only once, a lock after 5 failures (429 + Retry-After) and auditing, other
  sessions closing when MFA is turned on, turning it off needing the password and a
  code, the secret staying encrypted and not leaking into responses, setup without a
  session in a required role, administrator reset, rejection of an API token.
- Interface: tests for the login steps, required setup (no session until the codes are
  saved), the Settings panel and administrator reset; a live browser walkthrough with a
  real TOTP code.
