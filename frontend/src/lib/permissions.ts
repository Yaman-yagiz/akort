/**
 * Permission catalogue (same as backend `app/core/permissions.py`; the backend
 * test `test_rbac.py` checks that the two lists are equal).
 *
 * The UI uses permissions only to show/hide; the real decision is made on the
 * server. The translation lives under the `permissions.<resource>.<action>` key.
 */

export const GLOBAL_PERMISSIONS = [
  'users:read',
  'users:manage',
  'roles:read',
  'roles:manage',
  'audit:read',
  'audit:export',
  'credentials:manage',
  'webhooks:manage',
  'catalog:manage',
  'infrastructure:read',
  'infrastructure:operate',
  'projects:create',
  'projects:read_all',
  'governance:manage',
  'api_tokens:use',
] as const

export const PROJECT_PERMISSIONS = [
  'project:read',
  'project:update',
  'project:archive',
  'project:delete',
  'project:members',
  'project:governance',
  'dataset:write',
  'dataset:delete',
  'dataset:restricted',
  'labeling:annotate',
  'labeling:manage',
  'training:run',
  'training:delete',
  'evaluation:run',
  'evaluation:delete',
  'model:write',
  'model:promote',
  'model:approve',
  'model:delete',
  'export:run',
  'export:delete',
  'export:publish',
  'rag:run',
  'inference:run',
  'inference:use',
] as const

export type GlobalPermission = (typeof GLOBAL_PERMISSIONS)[number]
export type ProjectPermission = (typeof PROJECT_PERMISSIONS)[number]

const GLOBAL_SET = new Set<string>(GLOBAL_PERMISSIONS)

export function isGlobalPermission(code: string): code is GlobalPermission {
  return GLOBAL_SET.has(code)
}

/** Project permissions other than read: the answer to "can they write in this project". */
export const PROJECT_WRITE_PERMISSIONS: readonly ProjectPermission[] = PROJECT_PERMISSIONS.filter(
  (code) => code !== 'project:read',
)

/**
 * What a researcher could do in an old session without a permission list (the
 * old `RequireResearcher`). Delete, archive, upgrade, approve, publish and
 * membership used to be admin-only; the fallback rule stays that way.
 */
export const LEGACY_RESEARCHER_PERMISSIONS: ReadonlySet<string> = new Set([
  'project:read',
  'project:update',
  'dataset:write',
  'dataset:restricted',
  'labeling:annotate',
  'labeling:manage',
  'training:run',
  'evaluation:run',
  'model:write',
  'export:run',
  'export:delete',
  'rag:run',
  'inference:run',
  'inference:use',
  'projects:create',
  'api_tokens:use',
  'infrastructure:read',
])

/** Translation key: `dataset:write` -> `permissions.dataset.write`. */
export function permissionKey(code: string): string {
  return `permissions.${code.replace(':', '.')}`
}

/** Grouping by resource in the permission matrix (order as in the catalogue). */
export function groupByResource(codes: readonly string[]): Array<[string, string[]]> {
  const groups = new Map<string, string[]>()
  for (const code of codes) {
    const resource = code.split(':', 1)[0] ?? code
    const list = groups.get(resource) ?? []
    list.push(code)
    groups.set(resource, list)
  }
  return [...groups.entries()]
}

/** `/v1/auth/me` -> effective permissions. */
export interface UserPermissions {
  global: string[]
  /** Project permissions valid in every project (admin, auditor). */
  all_projects: string[]
  /** Project id -> permissions in that project. */
  projects: Record<string, string[]>
  /** Read-only account: cannot write regardless of project role. */
  read_only: boolean
}

/**
 * Whether a permission is held. `projectId`:
 * - if given, the permission in that project,
 * - if `null`, in any project,
 * - ignored for global permissions.
 */
export function hasPermission(
  permissions: UserPermissions,
  code: string,
  projectId: string | null,
): boolean {
  if (permissions.global.includes(code)) return true
  if (isGlobalPermission(code)) return false
  if (permissions.all_projects.includes(code)) return true
  if (projectId) return (permissions.projects[projectId] ?? []).includes(code)
  return Object.values(permissions.projects).some((codes) => codes.includes(code))
}
