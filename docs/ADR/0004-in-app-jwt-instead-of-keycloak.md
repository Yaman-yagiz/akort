# ADR-0004: In-app JWT instead of Keycloak

[Türkçe](0004-in-app-jwt-instead-of-keycloak.tr.md)

**Status:** Partly superseded by [ADR-0013](0013-oidc-sso.md) and [ADR-0017](0017-rbac.md) · **Date:** 2026-09

> [ADR-0013](0013-oidc-sso.md) added an OIDC client, so the line "OIDC is not implemented
> in this version" no longer holds. [ADR-0017](0017-rbac.md) replaced the three roles with
> a permission catalogue, built-in and custom roles, and project roles.
> [ADR-0015](0015-two-step-verification.md) added two-step verification for local
> accounts. In-app JWT with refresh rotation still works as described here, and Keycloak
> is still not hosted.

## Context

Akort started on one machine in a closed network with few users, at first a single
person. An external identity provider such as Keycloak offers full OIDC, federation and
user management, but it brings its own database, its own JVM and its own upgrade cycle.

## Decision

Authentication lives inside FastAPI: JWT access and refresh tokens with rotation, argon2
password hashing and role-based access control (RBAC) in the database. The
authentication logic sits behind an `AuthProvider` interface.

## Rationale

- For three roles and a few users, running Keycloak costs more than it gives.
- On one machine, every extra service takes memory and CPU away from GPU training.
- The `AuthProvider` interface leaves room for an OIDC provider later. This version does
  not implement one.

## Consequences

- Refresh tokens are rotated and tracked in the database by `jti`. An attempt to reuse
  one revokes all of the user's tokens.
- If `SECRET_KEY` changes, every session becomes invalid.
- The password policy is minimal (at least 8 characters). A corporate policy, if needed,
  belongs inside `AuthProvider`.
- There is no MFA, no password reset e-mail and no account lockout; see the
  [security model](../security.md).
