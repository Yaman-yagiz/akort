# ADR-0004: In-app JWT instead of Keycloak

**Status:** Partly superseded — [ADR-0013](0013-oidc-sso.md) · **Date:** 2026-09

> An OIDC client was added with ADR-0013. In-app JWT and refresh rotation remain valid as
> described in this record; the item "OIDC is not implemented in this version" no longer
> holds. The "three roles" model moved to a permission catalogue, built-in/custom roles
> and project roles with [ADR-0017](0017-rbac.md). Keycloak is still not hosted.

## Context

A home machine, a closed network and few users (one person at first). An external
identity provider (Keycloak) offers full OIDC, federation and user management, but it
comes with its own database, its own JVM and its own upgrade cycle.

## Decision

JWT inside FastAPI (access + refresh, with rotation), argon2 password hashing and RBAC in
the database are used. The authentication logic is abstracted behind an `AuthProvider`
interface.

## Rationale

- **Fit for scale:** For three roles and a few users, the cost of operating Keycloak is
  larger than the gain.
- **Resources:** On one machine, every extra service that competes with GPU training
  takes memory and CPU.
- **A door left open:** Thanks to the `AuthProvider` interface, an OIDC provider can be
  added later; it is **not implemented** in this version.

## Consequences

- Refresh tokens are rotated and tracked in the database by `jti`; an attempt to reuse
  one revokes all of the user's tokens.
- If `SECRET_KEY` changes, all sessions become invalid.
- The password policy is minimal (at least 8 characters); if a corporate policy is
  needed, it is applied inside `AuthProvider`.
- There is **no** MFA, password reset e-mail or account lockout — see
  `docs/security.md`.
