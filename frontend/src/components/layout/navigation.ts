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
 * Yan menunun yapisi (tek kaynak).
 *
 * Eskiden 16 oge uc gruba bolunmustu ve "Model" grubunda deney, olcum,
 * varlik ve yonetisim karisikti. Yeni sira yasam dongusunu izler:
 * Veri -> Deney -> Olcum -> Model; yonetim isleri katlanabilir bir gruptadir.
 * Rotalar DEGISMEDI: Registry, Modeller'in "Tum versiyonlar" gorunumudur;
 * Taramalar ve Karsilastir, Egitimler'in alt ogeleridir.
 */

export type NavBadgeKind = 'running' | 'pendingApprovals'

export interface NavItem {
  to: string
  labelKey: string
  icon: ComponentType<{ className?: string }>
  /** Ogeyi gormek icin gereken kuresel yetki (RBAC). */
  permission?: string
  /** Bu ogeyi etkin sayan baska rotalar (ayni verinin ikinci gorunumu). */
  aliases?: string[]
  badge?: NavBadgeKind
  /** Ikincil alt ogeler: ayri bir birincil oge sayilmaz. */
  children?: NavItem[]
}

export interface NavSection {
  key: string
  /** Baslik yoksa bolum basliksiz cizilir (Panel). */
  titleKey?: string
  /** Katlanabilir bolumun durumu kullanici tercihinde saklanir. */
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
        // Gelistirme amacli cikarim: modeli bir oturumda deneme ve olcme.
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

/** Menudeki tum ogeler (alt ogeler dahil), duz liste. */
export function flattenNav(sections: NavSection[] = NAV_SECTIONS): NavItem[] {
  return sections.flatMap((section) =>
    section.items.flatMap((item) => [item, ...(item.children ?? [])]),
  )
}

function matches(pathname: string, route: string): boolean {
  // Panel yalnizca kendisiyle eslesir (sondaki egik cizgi yok sayilir).
  if (route === '/app') return pathname.replace(/\/+$/, '') === route
  return pathname === route || pathname.startsWith(`${route}/`)
}

/**
 * Etkin menu ogesi: EN UZUN eslesen rota kazanir.
 *
 * `NavLink` ile `/app/runs` hem `/app/runs/compare` hem kendisi icin etkin
 * gorunuyordu; ust ve alt oge ayni anda vurgulaniyordu. Takma adlar
 * (ornegin `/app/registry` -> Modeller) da burada cozulur.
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

/** Etkin oge bu bolumde mi? Katli bolum etkin ogeyi gizlememeli. */
export function sectionContains(section: NavSection, target: string | null): boolean {
  if (!target) return false
  return section.items.some(
    (item) => item.to === target || (item.children ?? []).some((child) => child.to === target),
  )
}

/** Birincil (ust duzey) oge sayisi; katli bolum TEK oge sayilir. */
export function primaryItemCount(sections: NavSection[] = NAV_SECTIONS): number {
  return sections.reduce(
    (total, section) => total + (section.collapsible ? 1 : section.items.length),
    0,
  )
}
