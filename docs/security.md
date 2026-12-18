# Security model and known limits

[Türkçe](security.tr.md)

Akort is built to run on one machine for one team, inside a trusted network. This page
lists the protections that exist, where they live in the code, and what is deliberately
left out. Read it before you make an install reachable from anywhere other than a
workstation or an office network. To report a vulnerability, see
[SECURITY.md](../SECURITY.md).

## Deployment model

- One machine, one organisation. There is no multi-tenant isolation beyond projects and
  roles, and no high availability ([ADR-0014](ADR/0014-single-machine-and-install-profiles.md)).
- Only nginx is reachable from the network: the interface (443, or 8080 without TLS) and
  the S3 API for signed downloads (9443). The API, MinIO console, Prometheus, Grafana and
  MLflow bind to `127.0.0.1`.
- `ENVIRONMENT=prod` (set by the `spark` profile and `--lan`) refuses to start with a
  default or weak secret, with demo accounts, or with `CORS_ORIGINS=*`, and turns off the
  API documentation pages unless `API_DOCS_ENABLED=true`.
- Akort is not hardened for the public internet. If it must be reachable from outside,
  put it behind a VPN or an authenticating reverse proxy.

## Identity and access

| Topic | Status |
|---|---|
| Passwords | Argon2; unknown e-mails take the same time as wrong passwords |
| Login rate limiting | Per IP and e-mail in Valkey, plus nginx `limit_req` |
| MFA | TOTP with ten one-time recovery codes; can be required per role (`MFA_REQUIRED_ROLES`); five wrong codes lock the second step for 15 minutes ([ADR-0015](ADR/0015-two-step-verification.md)) |
| Single sign-on | OpenID Connect with state, nonce and PKCE ([ADR-0013](ADR/0013-oidc-sso.md)) |
| Sessions | Rotating refresh tokens; reuse of a rotated token revokes the session; a password change ends every other session; logout revokes the access token too |
| Roles | Permission catalogue (`resource:action`), global roles and per-project roles, custom roles. Every route declares its permission; a route without one is closed, and a test enforces it ([ADR-0017](ADR/0017-rbac.md)) |
| API tokens | Stored as SHA-256 hashes, shown once, scoped (`read`, `datasets:write`, `training:write`, `models:write`), expire within 365 days, never carry admin rights |
| Destructive actions | Deleting a dataset, model or checkpoint requires typing its name and a delete permission |

Known limits: the password policy is only a minimum length (no breached-password or
history check); there is no self-service password reset by e-mail; there is no list of
active sessions to end one by one.

## Secrets

- Install secrets live in `.env`. `SECRET_KEY` signs sessions and job tokens (separate
  HKDF sub-keys per purpose); `ENCRYPTION_KEY` encrypts stored secrets. Both can be
  rotated without logging everyone out ([operations.md](operations.md#rotating-keys)).
- Hugging Face, Kaggle and webhook secrets entered in the interface are encrypted in the
  database (Fernet) and can never be read back through the API, not even by an admin.
- A job only receives the token it needs: none for public models, a read token for
  gated models, a separate write token only for a publish job.
- Each job gets short-lived object-store credentials limited to its own paths (MinIO
  STS); there is no fallback to root credentials.
- Logs redact known secret names and the secret values in the configuration.
- CI runs gitleaks over the full history on every push.

## Running jobs

- The API never runs training and never executes a command it receives. Jobs start only
  from templates versioned in this repository; the image list is an allowlist and images
  are never pulled on demand. Only the install (`./run.sh`) pulls, from the project's
  release registry by commit, and retags the images to the allowlisted local names.
- Workers reach Docker only through a socket proxy that exposes containers, images,
  networks, volumes and info; exec, build, swarm and system calls are closed. The API
  container has no Docker access at all.
- Every job container runs as uid 1000 with `cap_drop: ALL`, `no-new-privileges`, a PID
  limit, a private IPC namespace, a read-only root file system and a memory limit taken
  from the host's free memory.
- Job containers sit on their own networks with only the object store, the API and
  (optionally) MLflow; never PostgreSQL or the queue. Jobs without internet access run on
  an `internal` network.
- Every container has a live supervisor; when a worker stops or dies, its containers are
  stopped within a minute.
- Webhooks resolve and check every target address (no loopback or link-local addresses,
  and by default no private ranges), pin the IP, do not follow redirects and are
  HMAC-signed.

Known limit: the socket proxy does not inspect the body of a container-create request,
so someone who takes over a worker could ask for a privileged container. Rootless Docker
or a separate runner host would close this gap.

## Data

- Backups: database and objects with a manifest and restore drills
  ([backup.md](backup.md)). Keys are never in the backup; only their fingerprints are.
- Encryption at rest is optional: LUKS for the data disk and SSE-S3 for objects
  ([install.md](install.md#encryption-at-rest-optional)).
- Publishing to the Hugging Face Hub is irreversible and gated: no demo versions, a known
  base-model license, a private repository by default, and the `export:publish`
  permission (maintainers and owners). Projects can require a second person's approval.

Known limits: there is no automatic anonymisation, no end-to-end "right to be forgotten"
flow, and no scan of weights for personal data before publishing.

## Supply chain

- Python and npm versions are pinned; the npm lock file carries integrity hashes. Python
  has no hash pinning.
- Every image carries the commit it was built from (`org.opencontainers.image.revision`).
- CI scans the API and web images with Trivy (fails on fixable critical issues) and keeps
  CycloneDX SBOMs. A weekly workflow runs `pip-audit` and `npm audit` and checks
  end-of-life dates.
- Release images are built by a workflow on GitHub-hosted runners and published to the
  GitHub Container Registry with an SBOM, a provenance attestation (`mode=max`) and a
  keyless cosign signature ([install.md](install.md#prebuilt-images)). An install pulls
  them by commit; `./run.sh --build` builds everything from source on the machine instead.
- Optional Unsloth images contain AGPL-3.0 files and are neither published nor built by
  default.

## Monitoring and audit

- An audit log records 40+ kinds of actions, including denied access. It has no update
  or delete endpoint, but the application's database role could still change it, and a
  retention job removes old rows. There is no hash chain or SIEM forwarding.
- `/metrics` is open unless `METRICS_TOKEN` is set; it is never exposed through nginx.
- Prometheus, Alertmanager and Grafana come with the `monitoring` profile. Alerts reach
  the platform's webhooks; there is no e-mail or SMS receiver.
