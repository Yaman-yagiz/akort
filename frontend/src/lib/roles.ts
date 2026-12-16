import type { TFunction } from 'i18next'
import type { RoleRecord } from '@/lib/types'

/** Hazir roller (backend `app/core/permissions.py`). */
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

/** Rolun arayuzdeki adi: hazir rolde ceviri, ozel rolde yoneticinin verdigi baslik. */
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

/** Secicide sunulacak proje rolleri: hazirlar once, sonra ozel roller. */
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
