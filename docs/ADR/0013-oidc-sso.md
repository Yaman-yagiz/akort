# ADR-0013: Single sign-on through an OIDC client, without hosting Keycloak

[Türkçe](0013-oidc-sso.tr.md)

**Status:** Accepted · **Date:** 2026-09 · **Supersedes:** [ADR-0004](0004-in-app-jwt-instead-of-keycloak.md) (partly)

## Context

[ADR-0004](0004-in-app-jwt-instead-of-keycloak.md) dropped Keycloak for a one-person setup
and left OIDC as an open door, "not implemented in this version". Installing Akort for a
team or an organization changes that assumption: the users already live in an identity
provider (IdP) such as Entra ID, Okta, Google Workspace or the organization's own
Keycloak. Giving them a second password is bad for security, because someone has to close
a leaver's access by hand, and bad for compliance.

This reopens ADR-0004 openly. Below is which of its reasons still hold and which do not.

## Decision

1. Akort becomes an OIDC client. It does not host an identity provider. Keycloak is not
   added to the compose files, because ADR-0004's resource argument (an extra JVM service
   competing with the GPU) still holds. The organization brings its own IdP.
2. The flow is Authorization Code with PKCE (S256), on the server side. The client
   secret stays in the backend.
3. Akort still issues its own JWT. The IdP only answers "who is this person"; the
   session, refresh rotation and RBAC stay inside the application, as in ADR-0004.
4. SSO is off by default (`OIDC_ISSUER` empty). While SSO is on, local accounts can still
   log in with a password, so an emergency administrator always exists.

## Security decisions

| Risk | Countermeasure |
|---|---|
| CSRF, session fixation | `state` lives in Redis for 10 minutes and is deleted when it is read (single use) |
| ID token replay | `nonce` is stored with the state and compared with the one in the token |
| Forged token | The signature is verified with the IdP's JWKS; `iss`, `aud` and `exp` are checked |
| Token leaking through the URL | The redirect back carries a 60-second, single-use handoff code instead of a token; the interface exchanges it for a token with a POST |
| Takeover of a local account | Someone who can change their e-mail at the IdP cannot attach to the local admin account: there is no automatic linking by default (`oidc_local_account_exists`). The identity is the `(issuer, subject)` pair, not the e-mail |
| Person disabled at the IdP | An SSO user cannot log in with a local password, so access ends together with the IdP account |
| Person removed from a group | If a role claim is configured (`OIDC_ROLE_CLAIM`), the IdP is authoritative: a person removed from a mapped group loses the role at the next login, and with no mapped group left they get the default role |
| Domain | Only organization e-mail addresses, with `OIDC_ALLOWED_DOMAINS` |
| Leaks into traces | The OIDC callback endpoint is excluded from OpenTelemetry tracing, because its query string carries the authorization code |

## Not implemented, and why

- SCIM (automatic provisioning and deprovisioning of users) is not implemented. It needs
  a separate set of server endpoints in Akort and configuration for each IdP. What exists
  instead: the user is created at the first SSO login and cannot log in once disabled at
  the IdP. The user record and its API tokens, however, are not closed automatically. An
  API token is independent of the IdP session: the token of a person disabled at the IdP
  works until an administrator deactivates the user in Akort (tokens of an inactive user
  are rejected) or revokes the token. This is a deliberate limit. The tokens' maximum
  lifetime of 365 days bounds it, and offboarding should include a "deactivate in Akort"
  step.
- SAML is not implemented. Every target IdP speaks OIDC, and two protocols mean two
  attack surfaces.
- Back-channel logout (the IdP ending the session) is not implemented. The Akort access
  token expires after 30 minutes, and the user's status is read again on every refresh.
- MFA for SSO users is the IdP's job. Two-step verification for local accounts came later
  ([ADR-0015](0015-two-step-verification.md)).

## Verification

- `tests/test_oidc.py` uses real RSA-signed tokens and covers state replay, a signature
  made with another key, a nonce mismatch, local account takeover, bypassing SSO with a
  local password, removal from a group, and the configuration endpoint not leaking
  secrets.
- End to end, `mock-oauth2-server` acted as a real IdP. The full login flow, role mapping,
  no token in the URL, rejection of a replayed handoff code and an SSO user being unable
  to log in with a local password were checked.

## Consequences

- ADR-0004 is marked as partly superseded: in-app JWT and RBAC remain valid, the line
  "OIDC is not implemented" no longer holds.
- New settings, documented in `.env.example`: `OIDC_ISSUER`, `OIDC_CLIENT_ID`,
  `OIDC_CLIENT_SECRET`, `OIDC_REDIRECT_URI`, `OIDC_FRONTEND_URL`, `OIDC_ROLE_CLAIM`,
  `OIDC_ROLE_MAP`, `OIDC_ALLOWED_DOMAINS` and `OIDC_DEFAULT_ROLE` (default `viewer`).
