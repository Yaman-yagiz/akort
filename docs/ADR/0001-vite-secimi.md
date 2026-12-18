# ADR-0001: Vite instead of Next.js for the frontend

**Status:** Accepted · **Date:** 2026-09

## Context

The interface is made of data-heavy screens behind a login, running on one machine in a
closed network. There is no requirement for server-side rendering (SSR) or search engine
visibility (SEO). The deployment target is a single service inside Docker Compose.

## Decision

Vite + React 18 + TypeScript is used. The production output is a static bundle served
by nginx.

## Rationale

- **Next.js's server layer is not free here:** it means a second Node runtime to operate,
  a second process to monitor, a second dependency tree to update and a second attack
  surface to patch. In return there is no SSR/SEO gain.
- **Dev loop:** Vite's HMR is noticeably fast on the heavy chart and table screens; this
  is the part touched most during development.
- **Deployment:** The `dist/` directory is copied into nginx. The health check is simple,
  restarts are instant and resource use is negligible.
- **The API boundary stays clear:** All data access goes through FastAPI. Next.js server
  actions / route handlers would make it easy to split business logic across two places.

## Consequences

- If a need that requires SSR comes up (for example a shareable public report page), this
  decision is revisited.
- Initial load size is managed with route-based code splitting (`React.lazy`); heavy
  libraries (Recharts) are in a separate chunk.
- Deep links are resolved in nginx with `try_files ... /index.html`.
