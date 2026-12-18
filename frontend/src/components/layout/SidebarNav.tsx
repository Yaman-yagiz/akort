import { ChevronRight } from 'lucide-react'
import { useId } from 'react'
import { useTranslation } from 'react-i18next'
import { Link, useLocation } from 'react-router-dom'
import { useNavPulse } from '@/hooks/insights'
import { cn } from '@/lib/utils'
import { useAuthStore } from '@/store/auth'
import { useUiStore } from '@/store/ui'
import {
  NAV_SECTIONS,
  activeNavTarget,
  sectionContains,
  type NavBadgeKind,
  type NavItem,
  type NavSection,
} from './navigation'
import { shortcutFor } from '@/lib/shortcuts'

type BadgeCounts = Record<NavBadgeKind, number>

function CountBadge({
  kind,
  count,
  compact,
}: {
  kind: NavBadgeKind
  count: number
  compact?: boolean
}) {
  const { t } = useTranslation()
  if (count <= 0) return null
  const label =
    kind === 'running'
      ? t('insights.nav.runningBadge', { count })
      : t('insights.nav.pendingBadge', { count })
  if (compact) {
    // In the collapsed menu only a dot: the number does not fit but the signal is not lost.
    return (
      <span
        className={cn(
          'absolute right-1.5 top-1.5 h-2 w-2 rounded-full ring-2 ring-surface',
          kind === 'running' ? 'animate-pulse-soft bg-signal' : 'bg-warn',
        )}
        title={label}
        data-nav-badge={kind}
      >
        <span className="sr-only">{label}</span>
      </span>
    )
  }
  return (
    <span
      className={cn(
        'ml-auto inline-flex h-4 min-w-4 shrink-0 items-center justify-center gap-1 rounded-full px-1.5',
        'font-mono text-2xs font-medium tabular-nums',
        kind === 'running' ? 'bg-signal/15 text-signal' : 'bg-warn/15 text-warn',
      )}
      title={label}
      data-nav-badge={kind}
    >
      {kind === 'running' && (
        <span className="h-1.5 w-1.5 animate-pulse-soft rounded-full bg-current" aria-hidden />
      )}
      <span aria-hidden>{count}</span>
      <span className="sr-only">{label}</span>
    </span>
  )
}

function NavEntry({
  item,
  active,
  collapsed,
  counts,
  child,
}: {
  item: NavItem
  active: boolean
  collapsed: boolean
  counts: BadgeCounts
  child?: boolean
}) {
  const { t } = useTranslation()
  const label = t(item.labelKey as never)
  const Icon = item.icon
  const keys = shortcutFor(item.to)
  return (
    <Link
      to={item.to}
      aria-current={active ? 'page' : undefined}
      title={collapsed ? label : keys ? `${label} (${keys.join(' ')})` : undefined}
      className={cn(
        'relative flex items-center rounded-panel text-xs font-medium transition-colors',
        // Child item (Sweeps, Compare): its icon starts at the parent item's label
        // alignment; this shows both the hierarchy and the icon.
        child ? 'gap-2 py-1.5 pl-9 pr-2.5 text-2xs' : 'gap-2.5 px-2.5 py-2',
        active
          ? 'bg-signal/10 text-signal ring-1 ring-signal/25'
          : 'text-ink-muted hover:bg-surface-raised hover:text-ink',
        collapsed && 'justify-center px-0',
      )}
    >
      <Icon className={cn('shrink-0', child ? 'h-3.5 w-3.5' : 'h-4 w-4')} aria-hidden />
      {!collapsed && <span className="truncate">{label}</span>}
      {collapsed && <span className="sr-only">{label}</span>}
      {item.badge && (
        <CountBadge kind={item.badge} count={counts[item.badge]} compact={collapsed} />
      )}
    </Link>
  )
}

function SectionItems({
  section,
  target,
  collapsed,
  counts,
  can,
}: {
  section: NavSection
  target: string | null
  collapsed: boolean
  counts: BadgeCounts
  can: (permission: string) => boolean
}) {
  return (
    <ul className="space-y-0.5">
      {section.items
        .filter((item) => !item.permission || can(item.permission))
        .map((item) => (
          <li key={item.to}>
            <NavEntry
              item={item}
              active={target === item.to}
              collapsed={collapsed}
              counts={counts}
            />
            {/* Child items (Sweeps, Compare) are not shown in the collapsed
                menu; the palette and the shortcuts reach them. */}
            {!collapsed && item.children && item.children.length > 0 && (
              <ul className="mt-0.5 space-y-0.5">
                {item.children.map((child) => (
                  <li key={child.to}>
                    <NavEntry
                      item={child}
                      active={target === child.to}
                      collapsed={collapsed}
                      counts={counts}
                      child
                    />
                  </li>
                ))}
              </ul>
            )}
          </li>
        ))}
    </ul>
  )
}

/**
 * Side menu: ~9 primary items in lifecycle order, a collapsible
 * "Yonetim" (Management) group and status badges (running training, pending approval).
 *
 * The badges come from ONE light request (`/v1/dashboard/pulse`); the
 * sidebar pulse uses the same response.
 */
export function SidebarNav({ collapsed = false }: { collapsed?: boolean }) {
  const { t } = useTranslation()
  const location = useLocation()
  const projectId = useUiStore((state) => state.activeProjectId)
  const adminOpen = useUiStore((state) => state.adminNavOpen)
  const setAdminOpen = useUiStore((state) => state.setAdminNavOpen)
  // Global permission needed to see the item (RBAC); refreshed when the user changes.
  const user = useAuthStore((state) => state.user)
  const canUse = useAuthStore((state) => state.can)
  const can = (permission: string) => Boolean(user) && canUse(permission, null)
  const { data: pulse } = useNavPulse(projectId)
  const groupId = useId()

  const counts: BadgeCounts = {
    running: pulse?.running_jobs ?? 0,
    pendingApprovals: pulse?.pending_approvals ?? 0,
  }
  const target = activeNavTarget(location.pathname)

  return (
    <nav className="flex-1 space-y-4 overflow-y-auto p-2" aria-label={t('insights.nav.main')}>
      {NAV_SECTIONS.map((section) => {
        if (!section.collapsible) {
          return (
            <div key={section.key}>
              {section.titleKey && !collapsed && (
                <p className="label-caps px-2 pb-1.5">{t(section.titleKey as never)}</p>
              )}
              <SectionItems
                section={section}
                target={target}
                collapsed={collapsed}
                counts={counts}
                can={can}
              />
            </div>
          )
        }
        // A collapsed section does not hide the active page; in the collapsed menu
        // the icons take little space anyway, so the section is always drawn open.
        const containsActive = sectionContains(section, target)
        const open = collapsed || adminOpen || containsActive
        const hiddenBadges = section.items.filter((item) => item.badge && counts[item.badge] > 0)
        return (
          <div key={section.key}>
            {!collapsed && (
              <button
                type="button"
                aria-expanded={open}
                aria-controls={groupId}
                disabled={containsActive}
                onClick={() => setAdminOpen(!adminOpen)}
                title={t('insights.nav.toggleAdmin')}
                className="flex w-full items-center gap-1.5 rounded-panel px-2 pb-1.5 text-left hover:text-ink disabled:cursor-default"
              >
                <ChevronRight
                  className={cn(
                    'h-3 w-3 shrink-0 text-ink-faint transition-transform',
                    open && 'rotate-90',
                  )}
                  aria-hidden
                />
                <span className="label-caps flex-1">{t(section.titleKey as never)}</span>
                {/* A pending approval must not become invisible while the group is closed. */}
                {!open &&
                  hiddenBadges.map((item) => (
                    <CountBadge key={item.to} kind={item.badge!} count={counts[item.badge!]} />
                  ))}
              </button>
            )}
            <div id={groupId} hidden={!open}>
              <SectionItems
                section={section}
                target={target}
                collapsed={collapsed}
                counts={counts}
                can={can}
              />
            </div>
          </div>
        )
      })}
    </nav>
  )
}
