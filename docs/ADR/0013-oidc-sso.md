# ADR-0013: Corporate SSO — an OIDC client without hosting Keycloak

**Status:** Accepted · **Date:** 2026-09 · **Supersedes:** [ADR-0004](0004-keycloak-cikarildi.md) (partly)

## Context

ADR-0004 removed Keycloak for a one-person home lab and left OIDC as an open door with
"not implemented in this version". Phase 5 of the product plan (the corporate layer)
changed this assumption: when the platform is installed for a team or an organization,
the users already live in an identity provider (Entra ID, Okta, Google Workspace, the
organization's own Keycloak). Giving them a second password is bad both for security
(access of a person who leaves has to be closed by hand) and for compliance.

This decision is reopened **openly, not silently**: which of ADR-0004's reasons still
hold and which do not is written below.

## Decision

1. The platform becomes an **OIDC client**; it **does not host** an identity provider.
   Keycloak is not added to compose — ADR-0004's resource reason (an extra JVM service
   competing with the GPU) still holds. The organization brings its own IdP.
2. Flow: **Authorization Code + PKCE (S256)**, on the server side. The client secret
   stays only in the backend.
3. The platform still issues **its own JWT**. The IdP only answers "who is this person";
   the session, refresh rotation and RBAC stay inside the application, as in ADR-0004.
4. SSO is **off by default** (`OIDC_ISSUER` empty). Local password login keeps working
   for local accounts while SSO is on (emergency administrator).

## Security decisions

| Risk | Countermeasure |
|---|---|
| CSRF / session fixation | `state` lives in Redis for 10 min and is **deleted when read** (single use) |
| ID token replay | `nonce` is stored with the state and compared with the one in the token |
| Forged token | The signature is verified with the IdP's JWKS; `iss`, `aud`, `exp` are checked |
| Token leaking in the URL | On the way back the URL carries not a token but a **60 s single-use handoff code**; the interface exchanges it for a token with a POST |
| Takeover of a local account | Someone who can change their e-mail at the IdP cannot attach to the local admin account: **there is no automatic linking by default** (`oidc_local_account_exists`). The identity is the `(issuer, subject)` pair, not the e-mail |
| Person disabled at the IdP | An SSO user cannot log in with a local password; access closes together with the IdP |
| Person removed from a group | If there is a role claim (`OIDC_ROLE_CLAIM`), the IdP **is authoritative**: a person removed from a mapped group loses the role at the next login. (In the first version the old roles were kept when the mapping came back empty; a test caught this.) |
| Domain | Only organization e-mails, with `OIDC_ALLOWED_DOMAINS` |
| Leaks in traces | The OIDC callback endpoint is excluded from OpenTelemetry tracing: its query string carries the authorization code |

## Not implemented, and why

- **SCIM (automatic user provisioning/deprovisioning): no.** For the IdP to create and
  disable users on the platform, SCIM needs a separate set of server endpoints on the
  platform and configuration per IdP. In this version the equivalent is: the user is
  created at the first SSO login and cannot log in once disabled at the IdP; but the
  record on the platform and its API tokens are **not closed** automatically. An API
  token is independent of the IdP session: the token of a person disabled at the IdP
  works until an administrator deactivates the user on the platform (tokens of an
  inactive user are rejected) or revokes the token. This is a deliberate limit; the
  tokens' maximum lifetime of 365 days bounds it, and a "deactivate on the platform" step
  should be added to the offboarding procedure.
- **SAML: no.** All target IdPs speak OIDC; two protocols mean two attack surfaces.
- **Revoking the session from the IdP (back-channel logout): no.** The platform access
  token expires in 30 minutes; the user's status is read again on refresh.
- **MFA:** for SSO users it is the IdP's responsibility. TOTP for local accounts was
  added on 2026-10-02 ([ADR-0015](0015-iki-adimli-dogrulama.md)).

## Verification

- `tests/test_oidc.py`: with real RSA-signed tokens — state replay, a signature with
  another key, nonce mismatch, local account takeover, bypass with a local password,
  removal from a group and the configuration endpoint not leaking secrets.
- Live: `mock-oauth2-server` was run as a real IdP; the full login flow, role mapping,
  no token in the URL, rejection of a replayed handoff code and an SSO user being unable
  to log in with a local password were verified.

## Consequences

- ADR-0004 is marked "partly superseded": in-app JWT and RBAC remain valid; the item
  "OIDC is not implemented" no longer holds.
- New settings: `OIDC_ISSUER`, `OIDC_CLIENT_ID`, `OIDC_CLIENT_SECRET`,
  `OIDC_REDIRECT_URI`, `OIDC_FRONTEND_URL`, `OIDC_ROLE_CLAIM`, `OIDC_ROLE_MAP`,
  `OIDC_ALLOWED_DOMAINS`, `OIDC_DEFAULT_ROLE` (default `viewer`) — `.env.example`.
