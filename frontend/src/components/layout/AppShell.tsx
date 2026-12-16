import {
  BookOpen,
  Keyboard,
  Lock,
  LogOut,
  Menu,
  Moon,
  PanelLeftClose,
  PanelLeftOpen,
  Search,
  Settings,
  Sun,
  X,
} from 'lucide-react'
import { useEffect, useState } from 'react'
import { useTranslation } from 'react-i18next'
import { Link, Outlet, useLocation, useNavigate } from 'react-router-dom'
import { Button, EmptyState } from '@/components/ui'
import { useAuthStore } from '@/store/auth'
import { useUiStore } from '@/store/ui'
import { permissionKey } from '@/lib/permissions'
import { cn } from '@/lib/utils'
import { openCommandPalette } from '@/lib/commandPalette'
import { openShortcuts } from '@/lib/shortcuts'
import { CommandPalette, GlobalSearchTrigger } from './CommandPalette'
import { KeyboardShortcuts } from './KeyboardShortcuts'
import { LanguageSwitcher } from './LanguageSwitcher'
import { ProjectSwitcher } from './ProjectSwitcher'
import { SidebarNav } from './SidebarNav'
import { SystemPulse } from './SystemPulse'

// Menu yapisi `navigation.ts` icindedir (tek kaynak); ayarlar ayrica alt
// cubukta her zaman gorunur: kisa ekranda menu kaysa da ulasilabilir.
const SETTINGS_ROUTE = '/app/settings'
const DOCS_ROUTE = '/app/docs'

export function AppShell() {
  const { t } = useTranslation()
  const navigate = useNavigate()
  const collapsed = useUiStore((state) => state.sidebarCollapsed)
  const toggleSidebar = useUiStore((state) => state.toggleSidebar)
  const theme = useUiStore((state) => state.theme)
  const toggleTheme = useUiStore((state) => state.toggleTheme)
  const user = useAuthStore((state) => state.user)
  const logout = useAuthStore((state) => state.logout)
  const [mobileOpen, setMobileOpen] = useState(false)
  const location = useLocation()

  // Sayfa degisince cekmece kapanir; aksi halde mobilde gezindikten
  // sonra icerik cekmecenin arkasinda kalir.
  useEffect(() => setMobileOpen(false), [location.pathname])

  // Cekmece acikken arka plan kaymaz.
  useEffect(() => {
    if (!mobileOpen) return
    const previous = document.body.style.overflow
    document.body.style.overflow = 'hidden'
    return () => {
      document.body.style.overflow = previous
    }
  }, [mobileOpen])

  return (
    // Kaydirma YALNIZCA sayfa govdesinde (PageBody) olur; belge kaymaz. Eskiden
    // konumlanmis atasi olmayan mutlak ogeler (or. birincil metrik hucresindeki
    // `sr-only` metinler) kaydirma alaninin disina tasiyor ve belgeyi uzatiyordu:
    // icerik bittikten sonra dis sayfa kaymaya devam ediyordu.
    <div className="relative flex h-full overflow-hidden bg-canvas">
      {/* Mobilde kenar cubugu bir cekmecedir; ekranin yarisini yemez. */}
      {mobileOpen && (
        <div
          className="fixed inset-0 z-40 bg-black/60 backdrop-blur-xs lg:hidden"
          onClick={() => setMobileOpen(false)}
          aria-hidden
        />
      )}

      <aside
        className={cn(
          'flex flex-col border-r border-line bg-surface transition-transform duration-200',
          'fixed inset-y-0 left-0 z-50 w-64 lg:static lg:z-auto lg:w-auto lg:shrink-0',
          'lg:translate-x-0 lg:transition-[width]',
          mobileOpen ? 'translate-x-0' : '-translate-x-full',
          collapsed ? 'lg:w-16' : 'lg:w-60',
        )}
      >
        <div className="flex h-14 items-center gap-2 border-b border-line px-3">
          <div className="grid h-8 w-8 shrink-0 place-items-center rounded-panel bg-signal/12 ring-1 ring-signal/30">
            <svg viewBox="0 0 32 32" className="h-5 w-5" aria-hidden>
              <path
                d="M6 22.5 L11.5 11 L16 19 L20 13.5 L26 22.5"
                fill="none"
                stroke="hsl(var(--signal))"
                strokeWidth="2.6"
                strokeLinecap="round"
                strokeLinejoin="round"
              />
              <circle cx="26" cy="9.5" r="2.4" fill="hsl(var(--data))" />
            </svg>
          </div>
          {!collapsed && (
            <div className="min-w-0">
              <p className="truncate text-sm font-semibold tracking-tight text-ink">
                {t('app.name')}
              </p>
              <p className="truncate text-2xs text-ink-faint">{t('app.tagline')}</p>
            </div>
          )}
        </div>

        {!collapsed && (
          <div className="border-b border-line p-3">
            <ProjectSwitcher />
          </div>
        )}

        <SidebarNav collapsed={collapsed} />

        {/* Kisa ekranda (ornegin 700 px) nabiz gizlenir: menu ogeleri ve
            ayarlar kaydirmadan gorunmeli. Ayni bilgi Altyapi sayfasinda. */}
        {!collapsed && (
          <div className="border-t border-line p-3 [@media(max-height:760px)]:hidden">
            <SystemPulse />
          </div>
        )}

        {/* Daraltilmis sidebar lg'de 64px genisliginde; dort ikon yan yana
            sigmaz ve tema/dil/cikis dugmeleri panelin disina tasardi.
            Daraltildiginda satir dikey yigina doner. Mobilde sidebar bir
            cekmecedir ve tam genistir, bu yuzden kural lg'ye kapsanir. */}
        <div
          className={cn(
            'flex items-center gap-1 border-t border-line p-2',
            collapsed && 'lg:flex-col lg:gap-1.5',
          )}
        >
          <Button
            size="icon"
            variant="ghost"
            className="lg:hidden"
            aria-label={t('app.close')}
            onClick={() => setMobileOpen(false)}
          >
            <X className="h-4 w-4" />
          </Button>
          <Button
            size="icon"
            variant="ghost"
            onClick={toggleSidebar}
            aria-label={collapsed ? t('insights.nav.expand') : t('insights.nav.collapse')}
          >
            {collapsed ? (
              <PanelLeftOpen className="h-4 w-4" />
            ) : (
              <PanelLeftClose className="h-4 w-4" />
            )}
          </Button>
          <Button
            size="icon"
            variant="ghost"
            onClick={toggleTheme}
            aria-label={theme === 'dark' ? t('app.theme.light') : t('app.theme.dark')}
          >
            {theme === 'dark' ? <Sun className="h-4 w-4" /> : <Moon className="h-4 w-4" />}
          </Button>
          <LanguageSwitcher compact />
          {!collapsed && (
            <div className="ml-1 min-w-0 flex-1">
              <p className="truncate text-2xs font-medium text-ink">{user?.display_name}</p>
              <p className="truncate text-2xs text-ink-faint">{user?.email}</p>
            </div>
          )}
          <Button
            size="icon"
            variant="ghost"
            aria-label={t('auth.logout')}
            onClick={async () => {
              await logout()
              navigate('/login')
            }}
          >
            <LogOut className="h-4 w-4" />
          </Button>
        </div>
      </aside>

      <main className="relative flex min-w-0 flex-1 flex-col overflow-hidden">
        {/* Ust cubuk her kirilimda gorunur: global arama uygulamanin her
            yerinden ulasilan bir ogedir ve ekranin ustunde, ortasinda
            durur. Mobilde kenar cubugu bir cekmecedir, bu yuzden menu ve
            tema dugmeleri burada kalir. */}
        <header className="relative flex h-14 shrink-0 items-center gap-2 border-b border-line bg-surface px-3">
          <Button
            size="icon"
            variant="ghost"
            className="lg:hidden"
            aria-label={t('insights.nav.openMenu')}
            aria-expanded={mobileOpen}
            onClick={() => setMobileOpen(true)}
          >
            <Menu className="h-4 w-4" />
          </Button>
          <p className="truncate text-sm font-semibold tracking-tight text-ink lg:hidden">
            {t('app.name')}
          </p>

          {/* Genis ekranda mutlak konumlandirma ile GERCEK ortalama: yan
              taraflardaki ogelerin genisligi degisse de arama kaymaz. */}
          <div className="ml-auto lg:absolute lg:left-1/2 lg:ml-0 lg:w-full lg:max-w-md lg:-translate-x-1/2">
            <Button
              size="icon"
              variant="ghost"
              className="lg:hidden"
              aria-label={t('palette.title')}
              onClick={openCommandPalette}
            >
              <Search className="h-4 w-4" />
            </Button>
            <GlobalSearchTrigger className="hidden lg:flex" />
          </div>

          <div className="flex items-center gap-1 lg:ml-auto">
            <div className="flex items-center gap-1 lg:hidden">
              <LanguageSwitcher compact />
              <Button
                size="icon"
                variant="ghost"
                onClick={toggleTheme}
                aria-label={theme === 'dark' ? t('app.theme.light') : t('app.theme.dark')}
              >
                {theme === 'dark' ? <Sun className="h-4 w-4" /> : <Moon className="h-4 w-4" />}
              </Button>
            </div>
            <Button
              size="icon"
              variant="ghost"
              className="hidden lg:inline-flex"
              onClick={openShortcuts}
              aria-label={t('insights.shortcuts.open')}
              title={`${t('insights.shortcuts.open')} (?)`}
            >
              <Keyboard className="h-4 w-4" />
            </Button>
            {/* Kilavuz her sayfadan tek tikla: menude yer kaplamaz (birincil
                oge sayisi sabit), ust cubukta etiketiyle durur. */}
            <Link
              to={DOCS_ROUTE}
              aria-label={t('nav.docs')}
              title={t('nav.docs')}
              className="inline-flex h-9 items-center gap-1.5 rounded-panel px-2 text-xs text-ink-muted transition-colors hover:bg-surface-raised hover:text-ink"
            >
              <BookOpen className="h-4 w-4" />
              <span className="hidden xl:inline">{t('nav.docs')}</span>
            </Link>
            {/* Ayarlar ust cubukta da durur: 900 px'lik ekranda menu kayinca
                ayarlar gorunmuyordu. */}
            <Link
              to={SETTINGS_ROUTE}
              aria-label={t('nav.settings')}
              title={t('nav.settings')}
              className="inline-flex h-9 w-9 items-center justify-center rounded-panel text-ink-muted transition-colors hover:bg-surface-raised hover:text-ink"
            >
              <Settings className="h-4 w-4" />
            </Link>
          </div>
        </header>
        <Outlet />
      </main>

      <CommandPalette />
      <KeyboardShortcuts />
    </div>
  )
}

export function PageHeader({
  title,
  description,
  actions,
  badge,
}: {
  title: string
  description?: string
  actions?: React.ReactNode
  badge?: React.ReactNode
}) {
  return (
    <header className="flex flex-wrap items-start justify-between gap-3 border-b border-line bg-surface px-4 py-3 sm:px-6 sm:py-4">
      <div className="min-w-0">
        <div className="flex items-center gap-2">
          <h1 className="truncate text-lg font-semibold tracking-tight text-ink">{title}</h1>
          {badge}
        </div>
        {description && <p className="mt-0.5 text-xs text-ink-muted">{description}</p>}
      </div>
      {actions && <div className="flex flex-wrap items-center gap-2">{actions}</div>}
    </header>
  )
}

export function PageBody({
  children,
  className,
}: {
  children: React.ReactNode
  className?: string
}) {
  // `relative`: mutlak konumlu alt ogeler (sr-only metinler, katmanlar) bu
  // kaydirma alanina baglanir; onunla kayar ve disina tasip belgeyi uzatmaz.
  return (
    <div className={cn('relative flex-1 overflow-y-auto p-4 sm:p-6', className)}>{children}</div>
  )
}

/**
 * Sayfa duzeyinde yetki (RBAC): yetkisi olmayan sayfanin formu yerine neden
 * acilamadigini gorur. Kapsam "herhangi bir proje"dir; nesne duzeyindeki
 * karar sunucudadir. Eskiden izleyici yeni egitim formunu acip gonderince
 * 403 aliyordu.
 */
export function RequirePermission({
  permission,
  children,
}: {
  permission: string
  children: React.ReactNode
}) {
  const { t } = useTranslation()
  const user = useAuthStore((state) => state.user)
  const can = useAuthStore((state) => state.can)
  if (user && !can(permission, null)) {
    return (
      <PageBody>
        {/* Sayfanin yerine gosterilir: basligi h1'dir (eskiden sayfada h1 yoktu). */}
        <EmptyState
          icon={Lock}
          titleAs="h1"
          title={t('app.unauthorizedTitle')}
          description={t('app.permissionRequired', { permission: t(permissionKey(permission)) })}
        />
      </PageBody>
    )
  }
  return <>{children}</>
}
