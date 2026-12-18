# ADR-0001: Vite instead of Next.js for the frontend

[Türkçe](0001-vite-over-nextjs.tr.md)

**Status:** Accepted · **Date:** 2026-09

## Context

The interface is a set of data-heavy screens behind a login. It runs on one machine in a
closed network, so it needs neither server-side rendering (SSR) nor visibility to search
engines (SEO). It is deployed as a single service in Docker Compose.

## Decision

The frontend uses Vite, React 18 and TypeScript. The production build is a static bundle
that nginx serves.

## Rationale

- The server layer of Next.js has a cost here and gives nothing back. It means a second
  Node runtime to operate and monitor, a second dependency tree to update and a second
  attack surface to patch, with no SSR or SEO gain in return.
- Vite's hot module replacement stays fast on the heavy chart and table screens, which
  are the screens that change most during development.
- Deployment is a copy of `dist/` into nginx. The health check is simple, restarts are
  instant and resource use is negligible.
- All data goes through the FastAPI backend, which keeps the API boundary clear. Next.js
  server actions and route handlers would make it easy to split business logic across
  two places.

## Consequences

- If a feature needs SSR (for example a shareable public report page), this decision is
  revisited.
- Route-based code splitting (`React.lazy`) keeps the initial download small; heavy
  libraries such as Recharts are in a separate chunk.
- nginx resolves deep links with `try_files ... /index.html`.
