import {
  Activity,
  Boxes,
  Cpu,
  Database,
  FileCheck2,
  FolderKanban,
  Gauge,
  GitCompare,
  LayoutDashboard,
  MessageSquareText,
  PackageOpen,
  ScrollText,
  Search,
  Settings,
  ShieldCheck,
  Sparkles,
  Tags,
} from 'lucide-react'
import type { ComponentType } from 'react'

/**
 * Structure of the side menu (single source).
 *
 * There used to be 16 items in three groups, and the "Model" group mixed
 * experiments, measurement, assets and governance. The new order follows the lifecycle:
 * Data -> Experiment -> Measurement -> Model; management tasks are in a collapsible group.
 * Routes DID NOT CHANGE: Registry is the "Tum versiyonlar" (all versions) view of
 * Models; Sweeps and Compare are child items of Trainings.
 */

export type NavBadgeKind = 'running' | 'pendingApprovals'

export interface NavItem {
  to: string
  labelKey: string
  icon: ComponentType<{ className?: string }>
  /** Global permission needed to see the item (RBAC). */
  permission?: string
  /** Other routes that make this item active (a second view of the same data). */
  aliases?: string[]
  badge?: NavBadgeKind
  /** Secondary child items: not counted as separate primary items. */
  children?: NavItem[]
}

export interface NavSection {
  key: string
  /** Without a title the section is drawn without a header (Dashboard). */
  titleKey?: string
  /** The collapsible section's state is stored in the user's preferences. */
  collapsible?: boolean
  items: NavItem[]
}

export const NAV_SECTIONS: NavSection[] = [
  {
    key: 'home',
    items: [{ to: '/app', labelKey: 'nav.dashboard', icon: LayoutDashboard }],
  },
  {
    key: 'data',
    titleKey: 'insights.nav.sections.data',
    items: [
      { to: '/app/datasets', labelKey: 'nav.datasets', icon: Database },
      { to: '/app/labeling', labelKey: 'nav.labeling', icon: Tags },
    ],
  },
  {
    key: 'experiment',
    titleKey: 'insights.nav.sections.experiment',
    items: [
      {
        to: '/app/runs',
        labelKey: 'nav.runs',
        icon: Activity,
        badge: 'running',
        children: [
          { to: '/app/sweeps', labelKey: 'nav.sweeps', icon: Sparkles },
          { to: '/app/runs/compare', labelKey: 'insights.nav.compare', icon: GitCompare },
        ],
      },
      { to: '/app/evaluations', labelKey: 'nav.evaluations', icon: FileCheck2 },
      { to: '/app/rag', labelKey: 'nav.rag', icon: Search },
    ],
  },
  {
    key: 'model',
    titleKey: 'insights.nav.sections.model',
    items: [
      {
        to: '/app/models',
        labelKey: 'nav.models',
        icon: Boxes,
        aliases: ['/app/registry'],
        // Inference for development: trying and measuring the model in a session.
        children: [{ to: '/app/inference', labelKey: 'nav.inference', icon: MessageSquareText }],
      },
      { to: '/app/exports', labelKey: 'nav.exports', icon: PackageOpen },
    ],
  },
  {
    key: 'admin',
    titleKey: 'insights.nav.sections.admin',
    collapsible: true,
    items: [
      {
        to: '/app/approvals',
        labelKey: 'nav.approvals',
        icon: ShieldCheck,
        badge: 'pendingApprovals',
      },
      { to: '/app/projects', labelKey: 'nav.projects', icon: FolderKanban },
      { to: '/app/hardware', labelKey: 'nav.hardware', icon: Cpu },
      { to: '/app/infrastructure', labelKey: 'nav.infrastructure', icon: Gauge },
      { to: '/app/audit', labelKey: 'nav.audit', icon: ScrollText, permission: 'audit:read' },
      { to: '/app/settings', labelKey: 'nav.settings', icon: Settings },
    ],
  },
]

/** All items in the menu (child items included), as a flat list. */
export function flattenNav(sections: NavSection[] = NAV_SECTIONS): NavItem[] {
  return sections.flatMap((section) =>
    section.items.flatMap((item) => [item, ...(item.children ?? [])]),
  )
}

function matches(pathname: string, route: string): boolean {
  // The dashboard only matches itself (a trailing slash is ignored).
  if (route === '/app') return pathname.replace(/\/+$/, '') === route
  return pathname === route || pathname.startsWith(`${route}/`)
}

/**
 * Active menu item: the LONGEST matching route wins.
 *
 * With `NavLink`, `/app/runs` looked active both for `/app/runs/compare` and for
 * itself; the parent and child items were highlighted at the same time. Aliases
 * (e.g. `/app/registry` -> Models) are resolved here too.
 */
export function activeNavTarget(
  pathname: string,
  sections: NavSection[] = NAV_SECTIONS,
): string | null {
  let best: { to: string; length: number } | null = null
  for (const item of flattenNav(sections)) {
    for (const route of [item.to, ...(item.aliases ?? [])]) {
      if (matches(pathname, route) && (!best || route.length > best.length)) {
        best = { to: item.to, length: route.length }
      }
    }
  }
  return best?.to ?? null
}

/** Is the active item in this section? A collapsed section must not hide the active item. */
export function sectionContains(section: NavSection, target: string | null): boolean {
  if (!target) return false
  return section.items.some(
    (item) => item.to === target || (item.children ?? []).some((child) => child.to === target),
  )
}

/** Number of primary (top-level) items; a collapsed section counts as ONE item. */
export function primaryItemCount(sections: NavSection[] = NAV_SECTIONS): number {
  return sections.reduce(
    (total, section) => total + (section.collapsible ? 1 : section.items.length),
    0,
  )
}
