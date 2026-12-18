import type { TFunction } from 'i18next'
import type { RoleRecord } from '@/lib/types'

/** Built-in roles (backend `app/core/permissions.py`). */
export const BUILTIN_GLOBAL_ROLES = [
  'admin',
  'security_auditor',
  'operator',
  'researcher',
  'viewer',
] as const
export const BUILTIN_PROJECT_ROLES = [
  'owner',
  'maintainer',
  'contributor',
  'approver',
  'viewer',
] as const

const GLOBAL = new Set<string>(BUILTIN_GLOBAL_ROLES)
const PROJECT = new Set<string>(BUILTIN_PROJECT_ROLES)

/** The role's UI name: translation for a built-in role, the admin's title for a custom one. */
export function roleTitle(
  t: TFunction,
  scope: 'global' | 'project',
  name: string,
  roles?: readonly RoleRecord[],
): string {
  if (scope === 'global' && GLOBAL.has(name)) return t(`settings.roleNames.${name}`)
  if (scope === 'project' && PROJECT.has(name)) return t(`settings.projectRoleNames.${name}`)
  const custom = roles?.find((role) => role.scope === scope && role.name === name)
  return custom?.title ?? name
}

/** Project roles offered in the picker: built-in ones first, then custom roles. */
export function projectRoleOptions(roles: readonly RoleRecord[] | undefined): string[] {
  const custom = (roles ?? [])
    .filter((role) => role.scope === 'project' && !role.is_builtin)
    .map((role) => role.name)
  return [...BUILTIN_PROJECT_ROLES, ...custom]
}

export function globalRoleOptions(roles: readonly RoleRecord[] | undefined): string[] {
  const custom = (roles ?? [])
    .filter((role) => role.scope === 'global' && !role.is_builtin)
    .map((role) => role.name)
  return [...BUILTIN_GLOBAL_ROLES, ...custom]
}
