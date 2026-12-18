# ADR-0015: Two-step verification (TOTP) for local accounts

[Türkçe](0015-two-step-verification.tr.md)

**Status:** Accepted · **Date:** 2026-10-02 · **Related:** [ADR-0013](0013-oidc-sso.md) (SSO)

## Context

Once Akort is reachable over a local network, the password is the only factor protecting
local accounts, the emergency administrator included. The security model listed MFA as
missing. Where SSO is used, the identity provider handles MFA
([ADR-0013](0013-oidc-sso.md)); but even with SSO on, the local administrator account
remains, and it is the most valuable target.

## Decision

1. TOTP (RFC 6238): HMAC-SHA1, 6 digits, 30 seconds. These are the defaults of all common
   authenticator apps; with other values some apps silently produce wrong codes. One step
   either side is accepted for clock drift. The implementation, `app/core/totp.py`, is
   tested with the official test vectors of the RFC and uses no external library.
2. Recovery codes: 10 codes of 10 characters each (without characters that are easy to
   confuse), each usable once. Only keyed digests are stored (HMAC-SHA256 with a sub-key
   derived from `SECRET_KEY`), so even a leaked database does not let anyone try them
   offline. The codes are shown only in the response that generates them.
3. The TOTP secret is encrypted with Fernet under an MFA-specific sub-key
   (`core/crypto`, `purpose`). It does not share a key with the stored user tokens
   ([ADR-0010](0010-encrypted-user-secrets.md)).
4. Login has two steps, and the password alone does not open a session. A correct
   password returns a 5-minute intermediate token (`type=mfa`), which is not accepted as
   an access token. The session opens once the code or a recovery code is verified.
5. The requirement is set per role with `MFA_REQUIRED_ROLES` (for example `admin`,
   `admin,researcher` or `*`). The default is empty, so MFA is optional and existing
   installs are not locked out by an update. A user in a required role without MFA who
   logs in with a password is taken to the setup screen without a session (setup uses
   the same intermediate token with `purpose=setup`). If the policy is turned on later,
   the refresh token of an older session is rejected. MFA cannot be turned off in a
   required role.
6. Brute force is limited. The same TOTP step is not accepted twice, and
   `MFA_MAX_FAILED_ATTEMPTS` (5) wrong codes in a row lock the second step for
   `MFA_LOCKOUT_MINUTES` (15). The failure counter is committed on every failure: the
   request ends with an error and its session is rolled back, so without a commit first
   the attempts would never be counted. Failures and the lock are written to the audit
   log (`auth.mfa_failed`, `auth.mfa_locked`).
7. Turning MFA on closes the user's other sessions, because they were opened without it.
   The session that made the request continues with a new token.
8. Turning MFA off needs the password and a valid code. An administrator reset (for a
   lost device) is confirmed by typing the user's e-mail address; it closes all of that
   user's sessions and any pending second step. Administrators cannot remove their own
   MFA this way.
9. SSO users are out of scope: their identity provider handles MFA (Google 2-Step
   Verification, Entra conditional access and so on), and the requirement is not applied
   to them.
10. API tokens cannot manage MFA (the `auth` tag is closed to tokens). Tokens are
    separate identities; tokens created before MFA was turned on keep working until they
    are revoked in Settings.

## Considered and not chosen

- WebAuthn and hardware keys (passkeys) resist phishing and are stronger. But the browser
  API needs a secure context (HTTPS) and a domain name (the RP ID), and with an internal
  CA every machine needs its own setup. TOTP works in every environment. WebAuthn can be
  added later as a second method.
- E-mail or SMS codes would add a dependency on a mail server or SMS gateway, and their
  security is weak (SIM swapping).
- The pyotp library: for an algorithm of about 40 lines, an implementation of our own
  tested against the RFC vectors was preferred over a new dependency.

## Verification

- `tests/test_mfa.py` covers the RFC 6238 vectors, the time window, reuse, the format and
  digest of recovery codes and the policy matrix. Against real Postgres and Redis it
  checks that the password alone opens no session, that the intermediate token is not an
  access token, that a code and a recovery code work only once, the lock after 5
  failures (429 with Retry-After) and its audit entries, that other sessions close when
  MFA is turned on, that turning it off needs the password and a code, that the secret
  stays encrypted and never appears in responses, setup without a session in a required
  role, the administrator reset, and the rejection of API tokens.
- In the interface, tests cover the login steps, the required setup (no session until
  the codes are saved), the Settings panel and the administrator reset. The flow was
  also walked through in a browser with a real TOTP code.
