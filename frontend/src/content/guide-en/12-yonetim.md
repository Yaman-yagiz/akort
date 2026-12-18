# Administration and security

This chapter is for the person who runs the platform. It explains who can see what, how sign-in
works, how tokens and secrets are stored, how training jobs are isolated from the machine, and
where every action is recorded. It ends with a checklist of what to do right after installing.

## The access model

Every action is protected by a permission (`resource:action`, for example `training:run` or
`dataset:delete`). Three conditions decide together whether a request is allowed; if one of them
fails, the request is refused:

```text
allowed = your roles grant the permission (globally or in that project)
          AND you can read the project (for project work)
          AND the API token's scope covers it (when the request comes with a token)
```

| Layer                          | What it decides                                                                                                                                  | Where it is set                                         |
| ------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------ | ------------------------------------------------------- |
| Global role (on the user)      | Organization-wide work: users, roles, audit, secrets, infrastructure, creating projects; for administrators and security auditors, every project | **Settings → Users**, or the identity provider with SSO |
| Project role (on a membership) | Data, training, evaluation, models, exports, sessions and approvals in that project                                                              | **Projects → Governance → Members**                     |
| Token scope                    | What a script or CI pipeline can do                                                                                                              | **Settings → API tokens**                               |

- Access is closed by default: every API route declares the permission it needs. A route that
  declares none stays closed with the `route_permission_missing` error, and a test lists every
  route to check this.
- Every refused request is written to the audit log as `permission.denied` (**Denied**), with the
  missing permission, the route and the user. The error message names the missing permission.
- An account whose global roles are all read-only (**Viewer**, **Security auditor**) can only
  read, whatever its project role.

> **Technical detail:** Roles and memberships are read from the database on every request, not
> from the token. When you change a role or deactivate an account, the change applies to the next
> request. The signed-in user's effective permissions are in the `permissions` field of
> `GET /api/v1/auth/me`. The interface shows or hides buttons based on it, but the server makes the
> real decision. The permission catalog is in `app/core/permissions.py`.

## Projects, members and quotas

Every dataset, training run, evaluation and model belongs to a project. The project is where the
access boundary is drawn.

### Who can see a project

- An **Administrator** signed in through the browser sees every project.
- Other users see only the projects they created (and so own) and the ones they are members of.
  Lists opened without choosing a project (runs, models and so on) also show only records from
  those projects.
- A request to a project you cannot access is refused with a 403 error and written to the audit
  log as `project.access_denied` (**Denied**).
- A resource of one project (a dataset version, checkpoint or model version) cannot be used in a
  job of another project. If you cannot access the resource's project, the request is refused with
  403; even if you can, the resource still cannot be used in another project. The only exception
  is an administrator signed in through the browser, and that use is logged.

> **Note:** Your project role decides what you can do in a project (see
> [Project roles](#project-roles) below). Administrators and security auditors see every project
> without being members; the auditor only reads.

### Adding and removing members

1. On the [Projects](/app/projects) page, click the shield icon (**Governance**) on the project
   card.
2. Open the **Members** tab.
3. Type the person's email, choose a **Project role** and click **Add**. You can change the role
   later with the selector in the table.

Members are managed by those with the `project:members` permission: the project owner and
administrators. Whoever creates a project becomes its owner. The rules:

- You cannot give anyone a role that carries a permission you do not have yourself, so nobody can
  raise their own access this way. A project owner, for example, cannot give anyone a custom role
  that can change the two-person rule (`project:governance`); an administrator does that.
- The last owner of a project cannot be removed or demoted (`last_project_owner`). Make another
  member an owner first.
- A person added without a role becomes a **Contributor**; a read-only account becomes a
  **Viewer**.

If no user is registered with the email you typed, you get an error. Users who sign in with single
sign-on (SSO) get their account at their first sign-in, so they must sign in once before you can
add them as members.

To remove a member, click **Remove member** and type the person's email to confirm. The person
loses access to the project; the records they created are not deleted. Adding, changing a role and
removing are written to the audit log as `project.member_add`, `project.member_role_change` and
`project.member_remove`.

### Archiving

- **Archive project** needs the `project:archive` permission (the project owner and
  administrators), and you confirm by typing the project name exactly. Archiving deletes no data:
  the project leaves the default list, and its open inference sessions are stopped.
- An archived project is read-only. Requests for new datasets, runs, evaluations, exports or edits
  are refused with `project_archived` (409). Reading, cancelling and stopping, deleting (cleanup),
  membership changes and unarchiving keep working.
- To bring a project back, use **Show archived** → **Restore** (again `project:archive`). No data
  was deleted, so you are not asked to type the name.
- There is deliberately no way to delete a project permanently, because a project ties datasets,
  runs, models and audit records together.

### Quotas

Quotas stop one project from using up the resources of the others on a shared machine. Only an
administrator changes them, on the **Governance → Rules and quotas** tab; other users see the
values and the **Usage this month** figures read-only.

| Field                      | Platform field          | Range         | Left empty |
| -------------------------- | ----------------------- | ------------- | ---------- |
| **Monthly GPU-hour quota** | `quota_gpu_hours_month` | 0 – 100,000   | Unlimited  |
| **Storage quota (GiB)**    | `quota_storage_gb`      | 0 – 1,000,000 | Unlimited  |

A comma also works as the decimal separator (`12,5`). If you type something that is not a number
(such as `12 hours`) or a negative value, a warning appears under the field and **Save** stays
disabled; the quota is never silently turned into unlimited.

```text
GPU-hours = Σ (GPU time of the project's runs in this calendar month, UTC) / 3600
storage   = checkpoints not deleted + run artifacts + export outputs + dataset files   (unit: GiB = 1024³ bytes)
```

A run's GPU time is counted like this: for a finished run, the measured duration; for a running
run, the time since it started; for an orphaned run, the time until its last heartbeat; for a demo
run, 0. Archived datasets count toward the storage quota too, because archiving does not delete
data.

Quotas apply when a job is created. Creating a run or a sweep checks both quotas; uploading data
checks the storage quota, including the size being uploaded. If `usage ≥ quota`, the new job is
not created, and the `quota_exceeded` error says which quota was exceeded and by how much. A
running job is never stopped halfway, because the GPU hours spent so far would be wasted. Quota
changes are written to the audit log as `project.governance_update`, with the old and new values.

> **Note:** Apart from quotas, there is a machine-wide disk threshold
> (`DISK_USAGE_THRESHOLD_PERCENT`, 85 by default). Above it, no new job or upload is accepted from
> any project. Details: [Hardware, memory and capacity](/app/docs/donanim).

For the **Two-person rule** on the same tab, see [Approvals](#approvals) below.

## Users and roles

### Global roles

A global role is given to a user, and a user can have more than one (for example Researcher and
Security auditor).

| Role (interface)      | Code               | Summary                                                                                                      |
| --------------------- | ------------------ | ------------------------------------------------------------------------------------------------------------ |
| **Administrator**     | `admin`            | Every permission, in every project                                                                           |
| **Security auditor**  | `security_auditor` | Audit records and their export, users and roles; sees every project read-only                                |
| **Platform operator** | `operator`         | Infrastructure operation, model catalog, credentials, webhooks; reaches project data only through membership |
| **Researcher**        | `researcher`       | Creates projects; in the projects it belongs to, has what its project role grants                            |
| **Viewer**            | `viewer`           | Read-only account: reads the projects it belongs to and never writes, whatever its project role              |

### Project roles

A project role is given to a membership and applies only in that project.

| Role (interface) | Code          | Summary                                                                                                      |
| ---------------- | ------------- | ------------------------------------------------------------------------------------------------------------ |
| **Owner**        | `owner`       | Everything in the project: members, archive, delete. The two-person rule and quotas stay with administrators |
| **Maintainer**   | `maintainer`  | Content management: delete, promote, approve, publish to the Hub; cannot manage members                      |
| **Contributor**  | `contributor` | Data, labeling, training, evaluation, export and sessions; no delete, promote or approve                     |
| **Approver**     | `approver`    | Reads the project and decides approval requests (the second pair of eyes)                                    |
| **Viewer**       | `viewer`      | Sees the project read-only                                                                                   |

The interface calls both the global `viewer` and the project `viewer` **Viewer**. The global one
is an account that can never write anywhere; the project one is a membership that only reads that
project.

### Permission table

| Action                                                                                             | Permission                                                                                | Viewer | Approver                        | Contributor | Maintainer | Owner             |
| -------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------- | ------ | ------------------------------- | ----------- | ---------- | ----------------- |
| See the project and its records                                                                    | `project:read`                                                                            | ✓      | ✓                               | ✓           | ✓          | ✓                 |
| Upload and edit data, datasheets                                                                   | `dataset:write`                                                                           | ✗      | ✗                               | ✓           | ✓          | ✓                 |
| See the content of a restricted dataset (preview, download, labeling)                              | `dataset:restricted`                                                                      | ✗      | ✗                               | ✓           | ✓          | ✓                 |
| Do labeling tasks, set up a labeling project                                                       | `labeling:annotate`, `labeling:manage`                                                    | ✗      | ✗                               | ✓           | ✓          | ✓                 |
| Start and cancel training, sweeps, evaluations, RAG                                                | `training:run`, `evaluation:run`, `rag:run`                                               | ✗      | ✗                               | ✓           | ✓          | ✓                 |
| Model versions and declarations, exports, opening an approval request                              | `model:write`, `export:run`                                                               | ✗      | ✗                               | ✓           | ✓          | ✓                 |
| Open an inference session, chat with a session                                                     | `inference:run`, `inference:use`                                                          | ✗      | ✗                               | ✓           | ✓          | ✓                 |
| Promote a stage (including overriding a quality gate with a reason)                                | `model:promote`                                                                           | ✗      | ✗                               | ✗           | ✓          | ✓                 |
| Approve or reject an approval request (approving a Hub publish also needs `export:publish`)        | `model:approve`                                                                           | ✗      | ✓ (reject only, for publishing) | ✗           | ✓          | ✓                 |
| Delete a ready data version, dataset, run, checkpoint, test set or export; archive a model version | `dataset:delete`, `training:delete`, `evaluation:delete`, `export:delete`, `model:delete` | ✗      | ✗                               | ✗           | ✓          | ✓                 |
| Publish to the Hugging Face Hub                                                                    | `export:publish`                                                                          | ✗      | ✗                               | ✗           | ✓          | ✓                 |
| Update project details                                                                             | `project:update`                                                                          | ✗      | ✗                               | ✗           | ✓          | ✓                 |
| Archiving, membership and project roles                                                            | `project:archive`, `project:members`                                                      | ✗      | ✗                               | ✗           | ✗          | ✓                 |
| Two-person rule and quotas                                                                         | `project:governance`                                                                      | ✗      | ✗                               | ✗           | ✗          | ✗ (administrator) |

Global permissions: seeing and managing users (`users:read`, `users:manage`), seeing roles and
defining custom ones (`roles:read`, `roles:manage`), audit records (`audit:read`, `audit:export`),
credentials (`credentials:manage`), webhooks (`webhooks:manage`), the model catalog
(`catalog:manage`), seeing and operating the infrastructure (`infrastructure:read`,
`infrastructure:operate`), creating projects (`projects:create`), reading every project
(`projects:read_all`) and creating your own API tokens (`api_tokens:use`). The **Audit Log** menu
item appears only for users with `audit:read`.

### Custom roles

The **Roles and permissions** panel under [Settings](/app/settings) shows every role and its
permissions. Click a row to see the role's permissions grouped by resource.

- **New role** (`roles:manage`, administrators) takes a **Name (identifier)** (lowercase letters,
  digits, `-` and `_`; it cannot be changed later), a **Scope** (global or project), a **Title**,
  a **Description** and the permissions. A global role can be marked **Read-only**.
- A project role carries only project permissions, and reading the project is always included. A
  global role's project permissions apply in every project.
- Built-in roles (shown with a lock icon) cannot be changed or deleted (`role_builtin`); their
  permissions come with the platform release.
- A custom role can be deleted only if no user or membership holds it (`role_in_use`); you
  confirm by typing the role's name.
- Creating, changing and deleting are written to the audit log as `role.create`, `role.update`
  (with the permissions before and after) and `role.delete`.

You give a custom global role to a user in the **Edit user** window, and a custom project role to a
member on the **Members** tab. The name of a custom global role also works in the SSO role mapping
(`OIDC_ROLE_MAP`) and in `MFA_REQUIRED_ROLES`.

### Creating a user

1. [Settings](/app/settings) → the **Users** panel → **Create user**.
2. Fill in **Email**, **Display name**, **Password** (at least 8 characters) and **Roles** (the
   global role).
3. Click **Create**.

The form takes one role; you add more global roles later with **Edit user**. The API
(`POST /api/v1/users`) accepts several roles and assigns `viewer` when none is given. Project
roles are given to memberships, not to users. The same email cannot be registered twice
(`email_taken`). There is no self-registration. After creating the user, add them as a member of
the projects they will work in; otherwise they cannot see those projects.

> **Warning:** Do not create a local account for someone who will sign in with SSO. If a local
> account with the same email exists, the SSO sign-in is not linked to it and is refused with
> `oidc_local_account_exists`. This is a deliberate guard against account takeover. SSO users get
> their account automatically at their first sign-in.

### Deactivating, changing roles, resetting passwords

In the **Settings → Users** table, the pencil icon at the end of a row (**Edit user**) opens a
window:

| Field            | What it does                                                                                                                                                |
| ---------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Display name** | The name shown in the interface                                                                                                                             |
| **Roles**        | One or more global roles (built-in or custom); at least one must be selected                                                                                |
| **Active**       | Turn it off to deactivate the user                                                                                                                          |
| **New password** | Left empty, the password does not change; at least 8 characters. Shown only for local accounts (an SSO account's password lives with the identity provider) |

Only the fields you change are sent. Your own row has no edit button; you change your own password
with **Change password** in the **Account** panel.

You can do the same through the API. An administrator uses the session's access token for this,
because an API token cannot reach user management:

```bash
curl -s -X PATCH https://<server>/api/v1/users/<user-id> \
  -H "Authorization: Bearer <access_token>" -H 'Content-Type: application/json' \
  -d '{"is_active": false}'
```

| Goal                    | Body                                           |
| ----------------------- | ---------------------------------------------- |
| Deactivate / reactivate | `{"is_active": false}` / `{"is_active": true}` |
| Change roles            | `{"roles": ["researcher"]}`                    |
| Reset the password      | `{"password": "at-least-8-characters"}`        |

- A deactivated user's requests are all refused: their open session, refresh token and API tokens
  are rejected on the next request. The account and its history are kept, and
  `{"is_active": true}` opens the account again.
- A role change is written to the audit log as `user.role_change`, with the old and new roles.
- A password reset by an administrator closes all of the user's sessions, because the account may
  have been taken over, and is written as `user.password_change`.

> **Tip:** When someone leaves, deactivate the account rather than delete it. That keeps the
> record of who trained each model and who uploaded each dataset.

### Deleting a user

In the **Users** table, click the bin icon (**Delete user**) and type the user's email exactly to
confirm. The email is asked for instead of the display name, because display names are not unique.

- Deleting is **permanent**. The ownership field of the records the user created becomes empty; the
  data itself is not deleted.
- Audit records stay readable, because the actor's email is stored separately.
- You cannot delete your own account; the button is not shown to you.

### Last administrator protection

So that the platform is never left without an administrator, three actions are refused
(`last_admin`) if no other active administrator would remain: deleting the last administrator,
deactivating them, or removing their administrator role.

## Sign-in and sessions

### Password sign-in

Passwords are stored as argon2 hashes; plain text is kept nowhere. The only password rule is
length: at least 8 and at most 256 characters.

You change your password in **Settings → Account → Change password** (**Current password**, **New
password**). When the password changes, all your other sessions close, and the current one goes on
with new tokens. Not only refresh tokens but also access tokens issued earlier stop working.

> **Technical detail:** A sign-in attempt with an email that does not exist is answered in the same
> time as a wrong password for an existing account (a dummy argon2 check is run). That way the
> response time does not reveal whether an email is registered.

### Session lifetimes

| Token                                                        | Lifetime   | Setting                            |
| ------------------------------------------------------------ | ---------- | ---------------------------------- |
| Access token                                                 | 30 minutes | `ACCESS_TOKEN_TTL_MINUTES`         |
| Refresh token                                                | 14 days    | `REFRESH_TOKEN_TTL_DAYS`           |
| MFA challenge token (password correct, waiting for the code) | 5 minutes  | `MFA_CHALLENGE_TTL_MINUTES` (1–30) |

The interface renews the access token by itself when it expires. The refresh token is replaced
with a new one every time it is used (rotation), and the new one again lives 14 days. So a session
nobody uses for 14 days ends, and a session in regular use goes on.

If a refresh token that has already been used (and replaced) comes back, it is treated as stolen:
all of the user's sessions close, and an `auth.refresh_reused` record is written. Two tabs of the
same browser refreshing at the same moment are kept apart from this (a 30-second grace window); in
that case only the second request is refused.

> **Warning:** **Sign out** closes only this session: its refresh token and the access token tied
> to it stop working at once (an access token carries the session it was issued for). Sessions on
> other devices go on. If you suspect one of your devices has been compromised, change your
> password; that closes the sessions on every device. The interface keeps its tokens in the
> browser's local storage (localStorage), so sign out when you finish on a shared computer.

### Sign-in rate limits

Three counters guard sign-in against brute-force and password-spraying attacks. All three live in
Redis, in a sliding time window (300 seconds by default, `LOGIN_RATE_LIMIT_WINDOW_SECONDS`):

| Counter                                     | Default limit | Setting                         | Against                                                                |
| ------------------------------------------- | ------------- | ------------------------------- | ---------------------------------------------------------------------- |
| Same address + same email, all attempts     | 10            | `LOGIN_RATE_LIMIT_PER_IP_EMAIL` | Brute force on one account. A successful sign-in resets it             |
| Same address, failed attempts (all emails)  | 100           | `LOGIN_RATE_LIMIT_PER_IP`       | Password spraying across many accounts                                 |
| Same email, failed attempts (all addresses) | 50            | `LOGIN_RATE_LIMIT_PER_EMAIL`    | An attacker who keeps changing address. A successful sign-in resets it |

Past a limit, the server answers `429` with a `Retry-After` header, and the interface shows "Too
many sign-in attempts. Try again later." An `auth.login_rate_limited` record is written once per
window. Setting a counter to `0` turns it off.

Actions inside a session that ask for the current password (changing the password, setting up or
turning off two-step verification) are limited too. Failed attempts are counted per user, with the
same limit and window as the email counter, and each is written as `auth.password_verify_failed`
(the detail says which action it was). Past the limit the answer is `429 reauth_rate_limited`; the
correct password resets the counter. So a stolen session cannot be used to guess the password
without limit. nginx also limits the sign-in endpoint to 30 requests per minute per client address,
with a burst allowance of 20 requests.

> **Technical detail:** If Redis cannot be reached, no rate limit is applied and an
> `auth.rate_limit_unavailable` warning is logged. This is deliberate: local password sign-in is
> the emergency way in, and a Redis outage must not lock the administrator out. The client address
> is read from the `X-Real-IP` header that nginx writes. Someone who reaches the API port directly
> can forge that header, which is why the per-email counter exists as well.

### Single sign-on (OIDC)

If your organization's users are already defined in an identity provider (Entra ID, Okta, Google
Workspace, your own Keycloak, or any other provider that supports OIDC), they can sign in with
that provider instead of a second password for Akort. Only OpenID Connect is supported, not SAML.

SSO is off by default (`OIDC_ISSUER` is empty). When it is on, the sign-in screen shows a **Sign in
with Corporate SSO** button; `OIDC_PROVIDER_NAME` replaces the name on the button. Local accounts
can still sign in with a password while SSO is on, so keep one administrator account local for
emergencies.

| Setting                                | What it does                                                                                                     | Default                                           |
| -------------------------------------- | ---------------------------------------------------------------------------------------------------------------- | ------------------------------------------------- |
| `OIDC_ISSUER`                          | The identity provider's issuer URL; SSO is off when empty                                                        | empty                                             |
| `OIDC_CLIENT_ID`, `OIDC_CLIENT_SECRET` | The client registered with the provider                                                                          | empty                                             |
| `OIDC_REDIRECT_URI`                    | The backend address the provider returns to (not the interface address); it must be registered with the provider | `http://localhost:8000/api/v1/auth/oidc/callback` |
| `OIDC_FRONTEND_URL`                    | The interface address the browser returns to after sign-in                                                       | `http://localhost:8080/login`                     |
| `OIDC_SCOPES`                          | The scopes requested                                                                                             | `openid email profile`                            |
| `OIDC_ROLE_CLAIM`, `OIDC_ROLE_MAP`     | The group or role claim, and its mapping to platform roles (JSON)                                                | empty, `{}`                                       |
| `OIDC_DEFAULT_ROLE`                    | The role given when nothing matches                                                                              | `viewer`                                          |
| `OIDC_ALLOWED_DOMAINS`                 | Allowed email domains, comma-separated                                                                           | empty (all)                                       |
| `OIDC_LINK_EXISTING_ACCOUNTS`          | Whether to link to a local account with the same email                                                           | `false`                                           |

A role mapping example: `OIDC_ROLE_CLAIM=groups`,
`OIDC_ROLE_MAP={"ml-admins": "admin", "ml-team": "researcher"}`.

- The user is created at the first SSO sign-in. What identifies the user is not the email but the
  provider's `(issuer, subject)` pair.
- If a role claim is configured and the token carries it, the provider is the source of truth for
  roles: they are rewritten from it at every sign-in. Someone removed from a mapped group loses
  that role at their next sign-in, and falls back to `OIDC_DEFAULT_ROLE` if no mapped group is
  left.
- If the provider sends no email, or marks the email as unverified, the sign-in is refused. If
  `OIDC_ALLOWED_DOMAINS` is set, other domains are refused.
- An SSO user has no usable local password and cannot sign in on the local sign-in form.
- The identity provider handles two-step verification for SSO users; Akort's MFA and
  `MFA_REQUIRED_ROLES` do not apply to them.

> **Warning:** Someone whose account is closed at the identity provider cannot sign in again, but
> their open session in Akort can go on through its refresh token, and their API tokens keep
> working. Automatic user provisioning and removal (SCIM) and session revocation from the provider
> (back-channel logout) are not in this release. Add "deactivate in Akort" to your offboarding
> procedure.

> **Technical detail:** The flow runs on the server, with Authorization Code + PKCE, so the client
> secret never reaches the browser. `state` and `nonce` are kept in Redis for 10 minutes and deleted
> as soon as they are read. The ID token's signature is verified with the provider's JWKS keys
> (`iss`, `aud`, `exp` and `nonce` are checked). Platform tokens are never written into a URL: on
> the way back the interface gets a single-use hand-off code valid for 60 seconds, and exchanges it
> for tokens in a separate POST request.

### Two-step verification

Two-step verification adds a 6-digit code from an authenticator app on your phone to the password.
Even if the password is stolen, no session opens without the code. It is for local (password)
accounts only.

The method is TOTP (RFC 6238): HMAC-SHA1, 6 digits, 30 seconds. That is the common default of
widely used apps such as Google Authenticator, Microsoft Authenticator, 1Password and Bitwarden.

```text
code = HOTP(secret, ⌊unix_time / 30⌋)  →  6 digits
accepted steps: the current step ± 1  (about 90 seconds in total, for clock drift)
```

#### Turning it on

Each user turns it on for themselves:

1. [Settings](/app/settings) → the **Two-step verification** panel → **Turn on**.
2. Enter your password → **Continue**.
3. Scan the QR code with your authenticator app. If you cannot scan it, enter the key shown into
   the app by hand (**Copy key**). The name shown in the app is the `MFA_ISSUER` setting (`Akort`
   by default).
4. Type the code the app shows into **Verification code** → **Verify and turn on**. If you do not
   confirm the setup within 15 minutes, you have to start again.
5. The 10 recovery codes are shown only once. Keep them with **Copy** or **Download (.txt)**,
   tick **I have saved these codes somewhere safe**, and click **Continue**.

Turning MFA on closes your sessions on other devices, because they were opened without it. The
session you are in goes on.

#### The second step at sign-in

When the password is correct, the session does not open yet: the **Two-step verification** screen
asks for the 6-digit code. You must enter it within 5 minutes of the password; after that you go
back to the password step. If your phone is not at hand, click **Use a recovery code** and enter
one of your recovery codes.

- The same code is never accepted twice, so a code someone watched you type or caught on the
  network cannot be reused while it is still valid.
- Each recovery code works once. A sign-in with a recovery code is written to the audit log with
  the number of codes left.

#### Recovery codes

The codes look like `abcde-fghjk` and avoid characters that are easy to confuse (i, l, o, 0, 1).
The server stores keyed hashes of the codes, not the codes, so even a leaked database does not let
anyone try them offline. The panel shows how many codes are left and warns when 3 or fewer remain.
**New recovery codes** asks for a valid code and invalidates all the old ones.

#### Required two-step verification (`MFA_REQUIRED_ROLES`)

Two-step verification is optional by default. To require it for certain roles, add a line like one
of these to `.env`:

```bash
MFA_REQUIRED_ROLES=admin              # administrators only
MFA_REQUIRED_ROLES=admin,researcher   # administrators and researchers
MFA_REQUIRED_ROLES=*                  # everyone
```

- A user whose role requires MFA and who has not set it up is sent to the **Set up two-step
  verification** screen after the password, before any session opens. They cannot use the
  application until they finish the setup and save their recovery codes.
- If the policy is turned on later, the existing session of a user without MFA is not renewed
  (`mfa_setup_required`); the user sets MFA up at the next sign-in.
- MFA cannot be turned off for a role that requires it (`mfa_required_by_policy`).
- SSO users are outside this policy.

#### Lockout

`MFA_MAX_FAILED_ATTEMPTS` wrong codes in a row (5 by default, range 3–20) lock the second step for
`MFA_LOCKOUT_MINUTES` minutes (15 by default, range 1–1440). The lock holds even with the correct
password, and the answer is `429` with `Retry-After`. Each wrong code is audited as
`auth.mfa_failed`, the lock as `auth.mfa_locked`. A correct code resets the counter.

> **Technical detail:** The failure counter is written to the database at every wrong attempt and
> committed on its own. The request ends in an error, so its database transaction is rolled back;
> without that separate write, brute-force attempts would never be counted. The sign-in rate limit
> (in Redis) and the MFA lock (on the user record) are independent of each other.

#### Administrator reset (lost device)

For a user who has lost both the phone and the recovery codes: in the **Settings → Users** table,
click the crossed-out shield icon in the user's row (**Reset two-step verification**) and type the
user's email to confirm.

- The user's MFA is removed and all their sessions close. If their role requires MFA, they set it
  up again at the next sign-in.
- An administrator cannot remove their own MFA this way; they use the normal way of turning it
  off.
- If `SECRET_KEY` has changed, MFA secrets can no longer be decrypted and the user gets the
  `mfa_secret_unreadable` error; the fix is again an administrator reset.
- The action is written as `user.mfa_reset`.

#### Turning it off

The **Two-step verification** panel → **Turn off**: you need both your password and a valid code
(or a recovery code). If your role requires MFA, it cannot be turned off.

> **Note:** API tokens can neither see nor manage MFA; MFA settings change only in a browser
> session. API tokens created before MFA was turned on keep working, so revoke them separately if
> needed.

## API tokens

An API token lets a CI pipeline or a script reach the platform without anyone's password. Each
token is created with a narrow scope and for a set time.

### Creating a token

1. [Settings](/app/settings) → **API tokens** → **Create token**.
2. Enter a **Name** that says where the token is used (for example "gitlab-ci training"), the
   **Scopes** and the **Lifetime (days)**.
3. The token is shown only in this window, and only once. Copy it somewhere safe and click **I
   saved it**.

Send the token in requests with the `Authorization: Bearer akt_…` header. Tokens start with
`akt_`. The server stores only the SHA-256 hash of the token, not the token itself, so a lost token
cannot be recovered: revoke it and create a new one.

### Scopes

| Scope            | What it allows                                                                                                             |
| ---------------- | -------------------------------------------------------------------------------------------------------------------------- |
| `read`           | Reading projects, datasets, runs, evaluations and models (the GET endpoints in areas open to tokens)                       |
| `datasets:write` | Uploading and validating datasets, datasheets and labeling                                                                 |
| `training:write` | Starting and cancelling training, sweep, evaluation, RAG and inference session jobs; OpenAI-compatible chat with a session |
| `models:write`   | Model version status, declarations and exports                                                                             |

A read-only account (**Viewer**, **Security auditor**) can create only `read` tokens. A token can
never do more than its owner: the scope and the user's permission in the project are checked
together.

### Lifetime, limits and revoking

- The lifetime is 90 days by default, at least 1 and at most 365. There are no tokens without an
  expiry.
- A user can have at most 25 active tokens at once.
- The list shows the token's prefix (`akt_ab12cd34`), not the token, along with its scopes, expiry
  and **Last used** time.
- To revoke, click **Revoke token** and type the token's name. Every script using the token loses
  access at once.
- An administrator can list every user's tokens through the API (`GET /api/v1/api-tokens?all=true`,
  with a browser session) and revoke any of them. The interface lists only your own tokens.
- A deactivated user's tokens are refused. A password change does not close tokens, because tokens
  are separate credentials.

### What a token cannot do

A token never carries administrator rights. Even an administrator's or auditor's token takes only
the read permissions from its global roles, and sees only the projects the user is a member of. A
leaked token is therefore not a key to every project.

Areas a token cannot reach at all: session and MFA actions, token management, users, credentials,
audit records, approvals, governance (the two-person rule and quotas), webhooks and the live event
stream. Areas such as projects, hardware and infrastructure are read-only with a token.

> **Technical detail:** Scope is checked in two ways, and both are closed by default. First, the
> route's permission maps to a scope: `dataset:*` and `labeling:*` to `datasets:write`;
> `training:*`, `evaluation:*`, `rag:*` and `inference:*` to `training:write`; `model:*` and
> `export:*` to `models:write`; read permissions to `read`. Permissions for managing users, roles,
> secrets, memberships and projects cannot be used with a token. Second, the request's route tag is
> checked: a write request with a token to a tag that no scope covers (a newly added endpoint, for
> example) is refused (`api_token_not_allowed`). A token without the needed scope gets
> `api_token_scope_missing`, and the error says which scope is required.

## Credentials

Downloading a model from a gated or private Hugging Face repository, publishing a model to the
Hub, and importing private Kaggle datasets all need a token. These tokens are secrets that belong
to a person; they are never built into an image or the repository, but entered in the interface.

### Storage: encrypted and never shown again

- A token is stored encrypted in the database with Fernet (AES-128-CBC + HMAC-SHA256), using a
  separate key derived from `SECRET_KEY` with HKDF-SHA256.
- Once saved, a token can never be read back through the API, not even by an administrator. The API
  returns only: **Configured** or **Not configured**, the source (**Entered in the app** or **From
  the environment**), the last 4 characters masked (**Stored token**), **Last changed** and
  **Changed by**.
- Every user can see this status, so that a researcher can understand why they cannot choose a
  gated model. Saving, deleting and testing need `credentials:manage`: administrators and platform
  operators.
- The audit log gets only the masked hint, never the value (`credential.set`, `credential.clear`).
- The secrets the interface can manage are a fixed list. `SECRET_KEY` and the database and MinIO
  passwords are not on it; they come only from the environment (`.env`).

> **Warning:** If `SECRET_KEY` changes, every stored token (and the MFA and webhook secrets) can no
> longer be decrypted. The application does not crash; the tokens show as **Not configured** and
> must be entered again. Do not change `SECRET_KEY` after installation, and keep it somewhere
> separate from the backup.

### Download token and publish token

The **Credentials** panel under [Settings](/app/settings) has three sections: two Hugging Face
tokens and one Kaggle token. Each is entered separately (**Save token**, **Replace token**). For
users with `credentials:manage` (administrators and platform operators), the header row of a
configured token shows the **Test** and **Remove token** buttons. The confirmation window that
opens with **Remove token** says what removing it will affect, and you confirm the removal there.
The Hugging Face tokens:

| Token                                               | What it is for                                                                        | Access it needs                 |
| --------------------------------------------------- | ------------------------------------------------------------------------------------- | ------------------------------- |
| **Hugging Face download token** (`hf_token`)        | Given only to jobs that download a model from a gated or private repository           | Read is enough, and recommended |
| **Hugging Face publish token** (`hf_publish_token`) | Given only to the Hub publishing job; training and evaluation containers never see it | Write is required               |

Without a publish token, Hub publishing is not queued (`hf_publish_token_missing`); the platform
does not fall back to the download token. Hugging Face tokens must start with `hf_`, be at least 20
characters long and contain no spaces; otherwise saving is refused. This is only a format check:
whether the token works is not tested when you save it.

For the download token, `HF_TOKEN` in `.env` is kept on purpose as a fallback for installations
without the interface (headless) and for CI; a value entered in the interface takes precedence. The
publish and Kaggle tokens have no environment fallback.

### Access badge and warnings

Each configured Hugging Face token shows an access badge: **Read access** or **Write access**. The
badge comes from asking the Hub, and the token itself is never in the response. The result is
cached for 10 minutes; if the Hub cannot be reached, no badge is shown. The panel warns about two
wrong setups:

- The download token has write access. It is given to jobs that use gated models, so a read-only
  token is recommended.
- The publish token has only read access. It cannot publish to the Hub.

A fine-grained token counts as having write access if it has a permission that starts with `repo.`
and ends with `.write` (writing to a repository).

### Testing a token

For users with `credentials:manage` (administrators and platform operators), each configured token
has a **Test** button. The server asks the real service about the token; nothing is written,
published or downloaded, and the token never appears on screen. The result shows an overall status
(**Working**, **Working, with warnings**, **Problem found** or **Could not be tested**) and a
detail line for each check:

| Token                           | What is tested                                                                                                                                                                                                                                                                                                                    |
| ------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Hugging Face download token** | The account and token name (Hub `whoami`); whether it is read-only; whether it can reach the repository of every gated model in the catalog (a HEAD request for `config.json`, at most 20 models). A repository it cannot reach shows as a warning: the token works, but you need to request access from that repository's owner. |
| **Hugging Face publish token**  | The account and token name; whether it has write access; which namespaces (your personal space, organizations) it can create repositories in.                                                                                                                                                                                     |
| **Kaggle token**                | A read-only Kaggle endpoint that requires authentication: it answers 401 without a token or with an invalid one, and lets a valid token through.                                                                                                                                                                                  |

The test also warns about permissions broader than needed: a classic _Write_ token can write to the
whole account, and for a fine-grained token the permissions the job does not need (creating
Inference Endpoints or billing, for example) are listed by name. Each test is written to the audit
log as `credential.test` (the result codes, never the token). A test also updates the access badge
at once.

### Which job gets which token

When a job starts, the platform decides how the job will reach Hugging Face, and passes a token to
the job's process as an environment variable (`HF_TOKEN`) only when it is needed:

| Decision   | When                                                                                                                                             | What the job gets  |
| ---------- | ------------------------------------------------------------------------------------------------------------------------------------------------ | ------------------ |
| `none`     | The model is public, comes from a local path, or is not a Hub repository                                                                         | No token           |
| `download` | The catalog entry is marked as gated (needing a token) and has no local path, or a repository outside the catalog cannot be read without a token | The download token |
| `publish`  | Only the Hugging Face Hub publishing job                                                                                                         | The publish token  |

For a repository outside the catalog, the platform sends one HEAD request to the Hub without a
token (it only asks whether `config.json` exists and downloads nothing), and caches the result for
1 hour. If the Hub cannot be reached, the download token is given so that the job does not break.
This decision applies to training, evaluation, export, RAG and inference session jobs alike.

> **Tip:** On Hugging Face, create a _Read_ token for downloads and a separate _Write_ token, or a
> _Fine-grained_ token that can write only to the target organization, for publishing. Do not enter
> one personal, full-access token in both places: the job container runs the model the user chose,
> and a malicious model could read any token it is given.

### Kaggle token

The third section of the same panel is the **Kaggle token** (`kaggle_token`). Public Kaggle
datasets download without a token; private datasets need one to be imported. You create the token
in the API section of your account settings on kaggle.com; new tokens start with `KGAT_`. The same
rules as for the Hugging Face tokens apply: only an administrator or platform operator saves or
removes it, it is stored encrypted, and it cannot be read back.

Older Kaggle keys are plain hexadecimal, so no prefix is required. The format check catches only
obvious mistakes: the token cannot be empty, cannot contain spaces, and must be at least 16
characters long. No read or write access badge is shown for the Kaggle token. If the token is
removed, only public Kaggle datasets can be imported. Kaggle competitions (`c/...`) cannot be
imported even with a token. For importing data, see
[Datasets and labeling](/app/docs/veri).

## Job isolation

Training, evaluation, export, RAG embedding and inference jobs run in separate containers that
process the model and data the user chose. A model from the Hub can run code while it loads. So the
job container is hardened on the assumption that untrusted code may run inside it.

### User input never runs as a command

- Users cannot write new templates; they only fill in the validated parameters of registered
  templates. The container's image and start command come only from the template registry,
  versioned in the repository; no text from the API is ever executed as a command. The parameters
  are written to the job directory as validated configuration.
- Images are local build tags on an allow list and are never pulled from a registry, so nobody
  else's image with the same name can be run.
- Only the worker containers can reach the Docker socket. The API container cannot reach Docker.
- A model id (such as `Qwen/Qwen2.5-1.5B-Instruct`) is data, not a command. When a model is added to
  the catalog, only `config.json` is read and the architecture is checked against an allow list;
  no weights or scripts are downloaded.

### Container hardening

With the `local-docker` provider, every job container starts with these Docker options:

| Setting                                 | What it does                                                                              | Configuration            | Default |
| --------------------------------------- | ----------------------------------------------------------------------------------------- | ------------------------ | ------- |
| Private IPC                             | The container does not see the host's shared memory and gets its own `/dev/shm`           | `JOB_SHM_SIZE`           | `8g`    |
| `cap_drop: ALL`                         | All Linux capabilities are dropped; GPU access is a device mount, not a capability        | —                        | on      |
| `no-new-privileges`                     | setuid programs cannot raise privileges                                                   | —                        | on      |
| Process limit (`pids_limit`)            | The number of processes and threads is limited, so a fork bomb cannot bring the host down | `JOB_PIDS_LIMIT` (≥ 256) | 8192    |
| Read-only root file system              | Malicious code cannot write to the image or its libraries                                 | `JOB_READ_ONLY_ROOTFS`   | `true`  |
| `tmpfs` (`/tmp` and the home directory) | Writable temporary space while the root is read-only; `nosuid,nodev`                      | `JOB_TMPFS_SIZE`         | `4g`    |

The only writable places are the mounted job directory, the Hugging Face cache, `/tmp` and the home
directory. Images run without root, as the `trainer` user with uid 1000. The training container
carries a job token that can write events only for its own run.

> **Tip:** If a template tries to write somewhere on the root file system and fails with
> "Read-only file system", the temporary workaround is `JOB_READ_ONLY_ROOTFS=false`. Report the
> problem so the template can be fixed.

### Per-job S3 credentials

Job containers do not reach MinIO with the root credentials. For each job, the worker gets
temporary credentials from MinIO, narrowed by a session policy: the job writes only to its own
prefixes (its own run, its own evaluation, its own export directory) and reads only the checkpoints
it needs. It cannot read another project's data or delete any object. The training container has no
access to the dataset bucket at all; the worker copies the data files into the job directory.

| Setting                                 | What it does                                                                                               | Default   |
| --------------------------------------- | ---------------------------------------------------------------------------------------------------------- | --------- |
| `S3_CREDENTIAL_MODE`                    | `scoped`: limited credentials per job. `root`: jobs reach MinIO with the root credentials, not recommended | `scoped`  |
| `SCOPED_CREDENTIALS_TTL_HOURS`          | Lifetime of the credentials for evaluation, export and RAG (1–8760)                                        | 72 hours  |
| `SCOPED_CREDENTIALS_TRAINING_TTL_HOURS` | Lifetime of the training credentials; credentials in use are not renewed                                   | 168 hours |

If the temporary credentials cannot be issued, the job does not start; the platform never falls
back to the root credentials. The training credentials' lifetime cannot be shorter than
`TRAINING_JOB_TIMEOUT_HOURS` (24 by default). If it is set shorter, the platform refuses to start,
because the credentials would expire before training ends and the checkpoints could not be
uploaded.

### Network separation

| Setting                                | The job's network                                                | What it can reach                                                                                  |
| -------------------------------------- | ---------------------------------------------------------------- | -------------------------------------------------------------------------------------------------- |
| `ALLOW_TRAINING_EGRESS=true` (default) | `akort_egress` (`TRAINING_NETWORK`)                              | The internet (model downloads), MinIO, MLflow, the API. Postgres and Redis are not on this network |
| `ALLOW_TRAINING_EGRESS=false`          | `akort_isolated` (`TRAINING_ISOLATED_NETWORK`, `internal: true`) | Only MinIO, MLflow and the API. No way out to the internet                                         |

- The worker checks the network at every start. If the network does not exist, if the network that
  must be closed to the internet is not `internal`, or if Postgres or Redis is attached to the
  internet-facing network, the job does not start.
- With egress off, the job runs in Hugging Face offline mode, so the model must be in the shared
  model cache. If it is not, preflight says that egress is off and the model is not in the cache,
  before the job is queued.
- The Hub publishing job goes to the internet by definition, so it runs on the network with egress
  whatever this setting says.

> **Technical detail:** If jobs with internet access shared a network with the database and the
> queue, a model's loading code could write a job to the queue and reach the Docker socket through
> the worker. The separate network cuts that path.

### `trust_remote_code` and untrusted models

Some Hugging Face repositories carry their own Python code, which runs when the model loads if
`trust_remote_code` is on.

- Training code and the tokenization preview load models with `trust_remote_code=False`, which is
  also the transformers default.
- The only place where it can be turned on is the inference session: the **Run code from the model
  repository (trust_remote_code)** checkbox is off by default. The **DGX Spark ·
  Qwen3.6-35B-A3B NVFP4** preset turns it on, so check the box before you start the session.
  Details: [Inference sessions](/app/docs/cikarim).
- General background: pickle-based weight files (`.bin`, `.pt`) can also run code while loading;
  the `safetensors` format cannot. The platform's container hardening and token separation limit
  this risk; they do not remove it. For models whose source you do not know, consider turning
  egress off.

### Apple Silicon (`local-process`) limits

On a Mac, training is not a container but a process on the host. So the container hardening above
and network-level isolation **cannot be applied**: with egress off, the process is only put into
Hugging Face offline mode, and preflight shows this as a warning. Per-job S3 credentials and token
separation still apply with this provider.

## Audit log

The [Audit Log](/app/audit) page is open to users with `audit:read`: administrators and security
auditors. Both also have `audit:export`, which exporting needs. The page answers "who did what,
when, to what, and with what result".

The API has no endpoint that edits or deletes audit records; it can only read and export them. The
only way records are deleted is the configured retention period (below), and that cleanup is
recorded too. There is no signature chain against tampering at the database level in this release,
so keep the number of people with direct database access small.

### What is recorded

Each row has **Time**, **Action**, **User**, **Object**, **Result** (**Success**, **Denied** or
**Error**), **IP**, browser details and **Detail** (JSON). The main actions:

| Group                 | Actions (code)                                                                                                                                                                                                                                                  |
| --------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Identity              | `auth.login` (the detail gives the method: `password`, `password+totp`, `password+recovery`, `oidc`), `auth.login_failed`, `auth.login_rate_limited`, `auth.logout`, `auth.refresh_reused`, `auth.mfa_failed`, `auth.mfa_locked`, `auth.password_verify_failed` |
| Users                 | `user.create`, `user.update`, `user.role_change`, `user.delete`, `user.password_change`, `user.mfa_enable`, `user.mfa_disable`, `user.mfa_reset`, `user.mfa_recovery_codes`                                                                                     |
| Projects              | `project.create`, `project.update`, `project.archive`, `project.unarchive`, `project.member_add`, `project.member_role_change`, `project.member_remove`, `project.governance_update`, `project.access_denied`                                                   |
| Permissions and roles | `permission.denied` (every refused permission request), `role.create`, `role.update`, `role.delete`                                                                                                                                                             |
| Data                  | `dataset.delete`, `dataset.classification_change`, `dataset.download_url`, and for restricted data `dataset.preview` and `dataset.restricted_access`                                                                                                            |
| Training and storage  | `training_job.create`, `training_job.cancel`, `checkpoint.delete`, `storage.purge_unregistered`                                                                                                                                                                 |
| Models                | `model_version.promote`, `model_version.promote_override` (a forced promotion with a reason), `model_version.status_change`, `model_version.delete`, `model_version.dossier_export`                                                                             |
| Exports               | `export.create`, `export.delete`, `artifact.download_url`                                                                                                                                                                                                       |
| Secrets and tokens    | `credential.set`, `credential.clear`, `api_token.create`, `api_token.revoke`                                                                                                                                                                                    |
| Approvals             | `approval.request`, `approval.approve`, `approval.reject`, `approval.cancel`                                                                                                                                                                                    |
| The audit log itself  | `audit.export`, `audit.retention_purge`                                                                                                                                                                                                                         |
| Other                 | `webhook.*`, `inference_session.*`, `rag_corpus.*`, `evaluation_suite.delete`, `base_model.import`                                                                                                                                                              |

The interface shows action codes as readable names: **Sign in** for `auth.login`, **Forced
promotion** for `model_version.promote_override`, and so on.

> **Note:** Every access to the content of a dataset classified as **Restricted** (preview,
> labeling, download link) is recorded, and its download links are short-lived: 300 seconds, against
> 3600 seconds for other classifications. For classification, see
> [Datasets and labeling](/app/docs/veri).

### Filtering

The filters at the top of the page are applied on the server:

- **Action**: a grouped list. It comes from the action definitions in the source code and shows
  how many records each value has; actions that appear in records but no longer have a definition
  in the code are listed too.
- **Object type** and **Result**.
- **User**: searches the actor's email (partial match).
- **From** and **To**: entered in local time and sent to the server as UTC.

### Exporting

The **JSONL** or **CSV** button at the top right downloads the log for an archive or a SIEM. Only
the **Action** and date filters apply; the user, object type and result filters do not affect the
export. Records are sorted from oldest to newest. The export is itself recorded as
`audit.export`.

### Confirmation for destructive actions

Actions that cannot be undone (deleting a user, dataset, checkpoint, export or evaluation suite;
archiving a project; resetting MFA; revoking a token; removing a member) open a confirmation
window. The button stays disabled until you type the name shown on the **Type to confirm:** line
(the resource's name, or the email for a user) exactly. The server runs the same check
(`confirmation_mismatch`), so the interface is not the only guard.

The body of these requests can also carry an optional `reason` field (at most 1000 characters),
which is written into the audit record's detail. The interface requires a reason when you cancel a
training run (**Reason for cancelling**). For deletes through the API, send the reason in the body:
`{"confirm_name": "...", "reason": "..."}`.

### Retention period

Audit records are kept forever by default (`AUDIT_RETENTION_DAYS=0`). If you set a number of days,
the CPU worker deletes records older than that every day, and records the deletion itself
(`audit.retention_purge`: how many records, before which date).

> **Warning:** Before you turn retention on, export the existing log as **JSONL** and archive it.
> The deletion cannot be undone.

## Approvals

When the **Two-person rule** is on in a project, promoting a model version and publishing it to the
Hugging Face Hub do not happen directly: an approval request is created, and it runs only when
someone other than the requester approves it. The full flow is in
[Models and publishing](/app/docs/modeller). What matters for administration:

- Only an administrator turns the rule on or off (**Governance → Rules and quotas**). The people the
  rule binds cannot turn it off.
- Opening a request needs `model:write` (Contributor and above); promoting directly needs
  `model:promote` (Maintainer, Owner). While the rule is on, a direct promotion is redirected to
  opening a request with `two_person_rule`, whatever your permissions.
- The approver must have `model:approve` in this project (**Approver**, **Maintainer**, **Owner**,
  an administrator) and must not be the requester (`self_approval_forbidden`). Approving a Hub
  publish also needs `export:publish`: publishing cannot be undone, so an Approver can only reject a
  publish request. The requester can only cancel their own request.
- When someone clicks **Approve and run**, the promotion gate is evaluated again against the
  current state; if a file has gone missing in the meantime, the request closes as **Failed**.
- Rejecting needs a written reason. Approval cannot be done with an API token, so a CI pipeline
  cannot approve its own request with someone else's token.
- Pending and past requests are on the [Approvals](/app/approvals) page; every step is written to
  the audit log as `approval.*`.

## Webhooks

A webhook sends a signed HTTP request to an outside address (a Slack or Teams channel, a CI system)
when something happens on the platform. Webhooks are managed by users with `webhooks:manage`
(administrators and platform operators): [Settings](/app/settings) → **Webhooks** → **Add webhook**.

| Event                                    | When                                                                                                                                                                                                                                                                                   |
| ---------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `run.completed`                          | A training run finished successfully                                                                                                                                                                                                                                                   |
| `run.failed`                             | A run failed, or its worker disconnected                                                                                                                                                                                                                                               |
| `run.time_limit_risk`                    | The measured ETA exceeds the job time limit (once per run)                                                                                                                                                                                                                             |
| `run.auto_resumed`                       | A training run that hit its time limit continued from its last checkpoint by itself                                                                                                                                                                                                    |
| `gate.blocked`                           | A promotion or publishing gate stopped a version                                                                                                                                                                                                                                       |
| `disk.threshold`                         | The disk threshold was exceeded; sent once when the threshold is crossed, and reset when use drops below it                                                                                                                                                                            |
| `approval.requested`, `approval.decided` | Two-person rule: an approval is waiting, or a decision was made                                                                                                                                                                                                                        |
| `alert.firing`, `alert.resolved`         | A monitoring alert fired or was resolved: disk above 85%, GPU above 83 °C, more than 5 jobs in the GPU queue, API 5xx rate above 5%. Sent while the monitoring profile (Prometheus + Alertmanager) is on; these are installation-wide, so they go only to webhooks with an empty scope |

- With **Scope** left empty, the webhook receives events from every project (and disk alerts); with
  a project selected, only that project's events.
- The **Signing secret** is at least 16 characters (**Generate** creates one), and the receiver must
  have the same secret. The secret and the full URL are stored encrypted and never shown again; the
  list shows a masked URL, because Slack and Teams URLs carry a token in their path.
- Each request carries the `X-Akort-Event`, `X-Akort-Delivery`, `X-Akort-Timestamp` and
  `X-Akort-Signature` headers. The signature covers the timestamp as well; the receiver should
  verify the signature and reject requests with an old timestamp:

```text
X-Akort-Signature = "v1=" + hex( HMAC-SHA256( secret, "<X-Akort-Timestamp>." + body ) )
```

- The target address is resolved and checked at send time. Loopback and cloud metadata (link-local)
  addresses are always blocked; private network addresses (10.x, 172.16.x, 192.168.x and so on) are
  accepted only when `WEBHOOK_ALLOW_PRIVATE_TARGETS=true`. Redirects are not followed.
- A failed delivery is retried up to 5 attempts in total, at growing intervals (30 s, 2 min,
  10 min, 30 min). Retries happen on connection errors and on 5xx, 408, 425 and 429 responses;
  other 4xx responses and targets blocked for security reasons count as permanent failures. You can
  also resend by hand with **Redeliver** in the **Delivery history**. **Send test notification** is
  for testing signature verification while you set up the receiver.
- Even if a notification cannot be sent, the action that triggered the event (a training run, for
  example) is not affected.

## Retention and backup

### What Akort deletes on its own

| What                           | Rule                                                                                                                                                                                                                     | Setting                                                                                         |
| ------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | ----------------------------------------------------------------------------------------------- |
| Checkpoints outside the policy | When a run ends, the best `keep_best_n` (1 by default) and last `keep_last_n` (2 by default) checkpoints, protected checkpoints and the run's best checkpoint (the source of a model version) stay; the rest are deleted | In the training configuration; the defaults are `DEFAULT_KEEP_BEST_N` and `DEFAULT_KEEP_LAST_N` |
| Unfinished uploads             | Uploads not completed within 24 hours are cancelled every night and their parts deleted                                                                                                                                  | —                                                                                               |
| Audit records                  | Only when `AUDIT_RETENTION_DAYS` > 0                                                                                                                                                                                     | `AUDIT_RETENTION_DAYS`                                                                          |

Checkpoint objects that have no record are not deleted by the hourly cleanup, only reported.
Deleting them is a separate step that you confirm. There is no button for it in the interface: it
is done through the API and needs `infrastructure:operate` (an administrator or platform
operator). First, `GET /api/v1/infrastructure/storage/unregistered-checkpoints` lists what would be
deleted and how much space it would free. Then
`POST /api/v1/infrastructure/storage/unregistered-checkpoints/purge`, with `prefixes` (and an
optional `reason`) in the body, deletes the prefixes you confirmed. Each prefix is checked again
right before it is deleted, and one that gained a record in the meantime is skipped (`skipped`).
The action is written to the audit log as `storage.purge_unregistered`. An API token carries no
global write permission, so this is done with the access token of a signed-in user. For the
checkpoint retention parameters, see [Training parameters](/app/docs/egitim-parametreleri).

### Backup

A backup covers the databases (the platform's and MLflow's) and the MinIO buckets (`datasets`,
`artifacts`, `exports`). The model cache and the Redis queue are not backed up.

```bash
make backup                                       # into ./backups/<time>
make backup dest=/mnt/backup                      # onto another disk
make restore-drill b=backups/<time>               # restore the backup into a temporary install and check it
```

- **`SECRET_KEY` and `ENCRYPTION_KEY` are deliberately left out of the backup**; the backup carries
  only the keys' fingerprints. Putting the key next to the encrypted data would defeat the
  encryption. Keep the keys apart from the backup, in a password manager or your organization's
  secret manager. If a key is lost, the data still comes back; only the encrypted secrets (tokens,
  webhook secrets, MFA secrets) must be entered again.
- The drill does not touch the running installation. A backup that has never been restored cannot be
  trusted, so run the drill as often as you back up.
- The backup directory contains user data; move it to encrypted storage.

For scheduling, disaster recovery and version compatibility, see
[docs/backup.md](https://github.com/Yaman-yagiz/akort/blob/main/docs/backup.md) in the repository.

### Encryption at rest

The database, datasets, checkpoints and exports should not sit on disk in plain form. The
installation has two layers (see "Encryption at rest" in
[docs/install.md](https://github.com/Yaman-yagiz/akort/blob/main/docs/install.md#encryption-at-rest-optional)):

- The data disk is encrypted with LUKS, which protects PostgreSQL (vector columns included) and
  every volume.
- Object-store encryption (SSE-S3): when `MINIO_KMS_SECRET_KEY` is set in `.env`, MinIO stores
  objects on disk with AES-256. `make encrypt-objects` encrypts objects written before that.
  Downloads, uploads and training work the same way on the platform.

`make verify-encryption` checks the encryption on the server and names any missing layer. **If the
object-store key is lost, the encrypted objects cannot be read**: keep it apart from the backup,
like `SECRET_KEY`.

## Not in this release

The following protections are not in this release. Do not plan your installation on the
assumption that they exist:

| Missing                                                                     | What to do today                                                              |
| --------------------------------------------------------------------------- | ----------------------------------------------------------------------------- |
| SAML                                                                        | OIDC only                                                                     |
| SCIM, session revocation from the provider                                  | Deactivate the user in Akort                                                  |
| Listing active sessions and closing them one by one                         | A password change or an MFA reset closes all sessions                         |
| Idle timeout                                                                | The access token lasts 30 minutes; a refresh token unused for 14 days expires |
| Password complexity rules, password history, forced change at first sign-in | Only the minimum length of 8 characters                                       |
| Hardware keys (WebAuthn, passkeys), SMS or email codes                      | TOTP and recovery codes                                                       |
| A signature chain on the audit log                                          | No API endpoint edits or deletes records; restrict database access            |

## Administrator checklist

Right after installing, before you open the machine to other users on the network:

1. Check the secrets. On the first install, `scripts/init_env.sh` generates `SECRET_KEY`, the
   database, MinIO and Redis passwords and the first administrator's password at random, and prints
   the administrator password once. A network-facing install must run with `ENVIRONMENT=prod`: in
   that mode the platform refuses to start with the repository's example values, a `SECRET_KEY`
   shorter than 32 characters, a Redis password shorter than 16 characters, demo accounts
   (`SEED_DEMO_USERS`) or `CORS_ORIGINS=*`.
2. Change the first administrator's password in **Settings → Account → Change password**. Changing
   `SEED_ADMIN_PASSWORD` in `.env` later does not change the existing account's password; the
   administrator account is created only if it does not exist.
3. Turn on MFA for the administrator account and put the recovery codes in a password manager. Then
   set `MFA_REQUIRED_ROLES=admin` (or `admin,researcher`).
4. Create a second administrator, with MFA. If one gets locked out, the other can reset them, and
   the last administrator protection then never ties you to a single account.
5. If you use SSO, set the `OIDC_*` settings, limit sign-in to your organization's domain with
   `OIDC_ALLOWED_DOMAINS`, set up the role mapping (`OIDC_ROLE_CLAIM`, `OIDC_ROLE_MAP`) and leave the
   default role as `viewer`. Keep the emergency administrator as a local account.
6. Give users the lowest access that works (most people **Researcher**, read-only users **Viewer**),
   and add them to projects with a suitable project role (usually **Contributor**).
7. Keep the Hugging Face tokens separate: a _Read_ token for downloads, and a separate _Write_ or
   _Fine-grained_ token for publishing. Check that the **Read access** and **Write access** badges in
   the panel are what you expect, and **Test** each token.
8. Check job isolation: keep `S3_CREDENTIAL_MODE=scoped` and `JOB_READ_ONLY_ROOTFS=true`. If data
   must not leave your organization, set `ALLOW_TRAINING_EGRESS=false` once the models you need are
   in the cache.
9. Set quotas and the two-person rule. On a shared machine, give every project a GPU-hour and a
   storage quota, and turn on the **Two-person rule** in projects whose models will be promoted to
   production.
10. Plan the audit log. If you need a retention period, export before you turn on
    `AUDIT_RETENTION_DAYS`, and add a regular export (JSONL) to your archiving routine.
11. Set up a webhook (optional): define a channel for the `run.failed`, `disk.threshold` and
    `approval.requested` events, and test signature verification with **Send test notification**.
12. Back up and run a drill: `make backup`, then `make restore-drill b=...`. Keep `SECRET_KEY`,
    `ENCRYPTION_KEY` and (if set) `MINIO_KMS_SECRET_KEY` apart from the backup. Check disk encryption
    with `make verify-encryption`.
13. Plan for people leaving: deactivate the user with **Settings → Users → Edit user**, which refuses
    their session and API tokens at once. With SSO, closing the account at the provider is not
    enough on its own.
