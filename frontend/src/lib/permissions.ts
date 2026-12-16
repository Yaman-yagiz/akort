/**
 * Yetki katalogu (backend `app/core/permissions.py` ile ayni; arka uc testi
 * `test_rbac.py` iki listenin esit oldugunu denetler).
 *
 * Arayuz yetkiyi yalnizca gostermek/gizlemek icin kullanir; asil karar
 * sunucudadir. Cevirisi `permissions.<kaynak>.<eylem>` anahtarindadir.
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

/** Okuma disindaki proje yetkileri: "bu projede yazabilir mi" sorusunun cevabi. */
export const PROJECT_WRITE_PERMISSIONS: readonly ProjectPermission[] = PROJECT_PERMISSIONS.filter(
  (code) => code !== 'project:read',
)

/**
 * Yetki listesi gelmemis eski oturumda arastirmacinin yaptigi isler (eski
 * `RequireResearcher`). Silme, arsiv, yukseltme, onay, yayin ve uyelik eskiden
 * yalnizca yoneticideydi; yedek kural da oyle kalir.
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

/** Ceviri anahtari: `dataset:write` -> `permissions.dataset.write`. */
export function permissionKey(code: string): string {
  return `permissions.${code.replace(':', '.')}`
}

/** Yetki matrisinde kaynaga gore gruplama (sira katalogdaki gibi). */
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

/** `/v1/auth/me` -> etkin yetkiler. */
export interface UserPermissions {
  global: string[]
  /** Butun projelerde gecerli proje yetkileri (yonetici, denetci). */
  all_projects: string[]
  /** Proje kimligi -> o projedeki yetkiler. */
  projects: Record<string, string[]>
  /** Salt okunur hesap: proje rolunden bagimsiz yazamaz. */
  read_only: boolean
}

/**
 * Yetki var mi. `projectId`:
 * - verilirse o projedeki yetki,
 * - `null` ise herhangi bir projede,
 * - kuresel yetkide yok sayilir.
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
