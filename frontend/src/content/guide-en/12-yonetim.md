# Administration and security

This chapter is for administrators and platform operators: access control, sign-in, API
tokens, credentials, job isolation, audit, approvals, notifications and backups.

## The access model

Every action is protected by a permission (`resource:action`, for example `training:run` or
`dataset:delete`). A request succeeds only if all three agree:

```text
allowed = a role grants the permission (globally or in that project)
          AND you can read the project (for project work)
          AND the API token's scope covers it (when a token is used)
```

- **Default deny:** every API route declares the permission it needs; a route without one is
  closed, and a test checks every route.
- **Denials are audited** with the missing permission, the route and the user.
- Roles are read from the database on every request, so a change applies to the next request.

## Users and roles

**Global roles** (on the account): Administrator, Security auditor, Platform operator,
Researcher, Viewer. **Project roles** (on a membership): Owner, Maintainer, Contributor,
Approver, Viewer. The table in [Getting started](/app/docs/baslangic#roles) shows what each
project role can do. Administrators can also define custom roles.

- Administrators create accounts in **Settings → Users**; there is no self-registration.
- Deactivating an account takes effect on its next request and rejects its API tokens.
- The last active administrator cannot be deactivated or demoted.

## Projects, members and quotas

Project owners add **Members** with a project role in **Projects → Governance**. An
administrator can set a monthly GPU-hour quota and a storage quota per project; a job that
would exceed a quota is not created, and a running job is never stopped for it. Archiving a
project hides it and stops its open inference sessions.

## Sign-in and sessions

- Passwords are hashed with argon2; the only rule is length (8–256 characters). **Change
  password** signs out every other session.
- Access tokens last 30 minutes and refresh automatically; a session unused for 14 days ends. A
  reused refresh token is treated as stolen and signs out every session of that user.
- Sign-in is rate-limited per email and per address.
- **Single sign-on (OIDC):** off by default. When configured, users are created on first
  sign-in, roles can be mapped from a group claim, and local password sign-in keeps working for
  an emergency administrator. SAML and SCIM are not supported: deactivate departing users in
  Akort too.

### Two-step verification

Local accounts can turn on TOTP in **Settings → Two-step verification**: scan the QR code, enter
a code, and save the 10 **Recovery codes** shown once. At sign-in, **Use a recovery code** works
when the phone is not at hand. An administrator can require it for chosen roles
(`MFA_REQUIRED_ROLES`) and can reset a user's two-step verification.

## API tokens

Scripts and CI use API tokens instead of passwords: **Settings → API tokens → Create token**,
with a name, **Scopes** and a **Lifetime (days)**. The token (`akt_…`) is shown once; the server
keeps only its hash.

| Scope | Allows |
|---|---|
| `read` | Reading projects, datasets, runs, evaluations, models |
| `datasets:write` | Uploading and validating datasets, datasheets, labeling |
| `training:write` | Starting and cancelling training, sweeps, evaluations, RAG and inference sessions; chatting with a session |
| `models:write` | Model version status, declarations and exports |

Lifetime is 90 days by default (1–365); a user can hold 25 active tokens. A token is **never an
administrator**: it gets only read permissions from global roles, sees only the owner's projects,
and cannot manage users, credentials, tokens, approvals, webhooks or the audit log. **Revoke
token** cuts access at once.

## Credentials

**Settings → Credentials** holds the Hugging Face and Kaggle tokens. They are encrypted, never
shown again, and given only to the jobs that need them.

- **Hugging Face download token:** read access, for gated or private models.
- **Hugging Face publish token:** a separate write token, used only by Hub publishing.
- **Test** checks a token against the service and shows its access level.

## Job isolation

Training, evaluation, export, embedding and inference jobs may load code from a model
repository, so their containers assume untrusted code:

- The image and command come only from the template registry in this repository. Nothing from
  the API is executed as a command, and images are never pulled from a registry.
- Containers run as an unprivileged user with all capabilities dropped, no new privileges, a
  read-only root file system, and memory and process limits.
- Each job gets temporary object-store credentials limited to its own paths; if they cannot be
  issued, the job does not start.
- Jobs run on their own network, without the database or the queue. With egress off, jobs run
  in Hugging Face offline mode from the shared model cache.
- `trust_remote_code` is off everywhere except an explicit checkbox when opening an inference
  session.

On macOS, jobs run as host processes, so container isolation does not apply.

## Audit log

[Audit Log](/app/audit) (administrators and security auditors) records sign-ins, permission
denials, every create, change and delete, downloads, promotions and overrides, approvals and
settings changes. Filter by user, action, project or date, and export to JSONL. Destructive
actions ask you to type the item's name. Records are kept forever unless
`AUDIT_RETENTION_DAYS` is set.

## Approvals

With the **Two-person rule** on a project, promotion and Hub publishing need another person's
approval in [Approvals](/app/approvals). Rejecting needs a note, nobody approves their own
request, and approval cannot be done with an API token.

## Webhooks

**Settings → Webhooks → Add webhook** sends signed HTTP requests for events such as
`run.completed`, `run.failed`, `gate.blocked`, `disk.threshold`, `approval.requested` and
monitoring alerts. Each request carries `X-Akort-Event`, `X-Akort-Delivery`,
`X-Akort-Timestamp` and `X-Akort-Signature`:

```text
X-Akort-Signature = "v1=" + hex( HMAC-SHA256( secret, "<X-Akort-Timestamp>." + body ) )
```

Loopback and cloud metadata addresses are always blocked; private network addresses only when
`WEBHOOK_ALLOW_PRIVATE_TARGETS=true`. Failed deliveries are retried up to five times. **Send
test notification** checks your receiver's signature verification.

## Retention and backup

- After a run, only the best `keep_best_n` and last `keep_last_n` checkpoints (plus protected
  ones and the one behind a model version) are kept.
- `make backup` saves the databases and object-store buckets; `make restore-drill` restores a
  backup into a temporary install and checks it. A backup you have never restored is not a
  backup.
- `SECRET_KEY` and `ENCRYPTION_KEY` are deliberately **not** in the backup. Keep them in a
  password manager; without them, encrypted secrets must be entered again.
- For data at rest, put the data directory on an encrypted disk (LUKS) and set
  `MINIO_KMS_SECRET_KEY` to encrypt objects. `make verify-encryption` reports what is missing.

## Not in this release

| Missing | Instead |
|---|---|
| SAML, SCIM | OIDC; deactivate users in Akort |
| Listing and closing individual sessions | Changing the password closes all of them |
| Password complexity rules | Minimum length only |
| WebAuthn, passkeys, SMS codes | TOTP and recovery codes |
| A signed audit chain | No API to edit or delete audit records; restrict database access |

## Administrator checklist

1. Run with `ENVIRONMENT=prod` on a network-facing install; Akort refuses to start there with
   example secrets or a wildcard CORS origin.
2. Change the first administrator's password, turn on two-step verification, and create a second
   administrator.
3. Give people the lowest role that works (most are Researchers; project role Contributor).
4. Use separate Hugging Face tokens for download (read) and publishing (write), and **Test**
   both.
5. Keep scoped storage credentials and the read-only root file system on. Turn egress off after
   the models you need are cached, if data must not leave the network.
6. Set quotas and the two-person rule where several teams share the machine.
7. Schedule backups and restore drills, and keep the keys outside the backup.
