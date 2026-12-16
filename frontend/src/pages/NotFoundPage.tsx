import { ArrowLeft, Compass, Search } from 'lucide-react'
import { useTranslation } from 'react-i18next'
import { Link, useLocation, useNavigate } from 'react-router-dom'
import { PageBody } from '@/components/layout/AppShell'
import { Button, Panel, PanelBody } from '@/components/ui'
import { commandModifierLabel, openCommandPalette } from '@/lib/commandPalette'
import { cn } from '@/lib/utils'
import { useAuthStore } from '@/store/auth'

/**
 * Bilinmeyen adres.
 *
 * Eskiden `*` rotasi kullaniciyi sessizce pazarlama sayfasina atiyordu:
 * oturumlu biri `/app/yanlis-yol` yazinca "Giris yap" dugmesini goruyordu ve
 * neyin yanlis gittigini anlamiyordu. Artik `/app` altinda kabugun (menu,
 * arama) ICINDE, kok duzeyde ise tek basina bir 404 sayfasi cizilir.
 */

// Baglanti bir dugme gibi gorunur ama gercek bir baglantidir (yeni sekmede
// acilabilir, adres cubugunda gorunur).
const linkButton =
  'inline-flex h-9 items-center justify-center gap-2 whitespace-nowrap rounded-panel px-4 text-sm font-medium transition-colors focus-visible:outline-hidden focus-visible:ring-2 focus-visible:ring-signal/40'
const primaryLink = cn(linkButton, 'bg-signal text-signal-ink hover:bg-signal/90')
const secondaryLink = cn(
  linkButton,
  'border border-line bg-surface-raised text-ink hover:border-line-strong',
)

function NotFoundBody({ standalone }: { standalone: boolean }) {
  const { t } = useTranslation()
  const navigate = useNavigate()
  const location = useLocation()
  const user = useAuthStore((state) => state.user)
  // Ilk giris noktasinin anahtari "default"tur: uygulama icinde geri
  // gidilecek bir sayfa yoksa "Geri" dugmesi kullaniciyi siteden cikarirdi.
  const canGoBack = location.key !== 'default'

  return (
    <div className="mx-auto flex max-w-md flex-col items-center gap-4 text-center">
      <div className="rounded-full border border-line bg-surface-raised p-3">
        <Compass className="h-5 w-5 text-ink-faint" aria-hidden />
      </div>
      <div className="space-y-1.5">
        <p className="font-mono text-2xs text-ink-faint">404</p>
        <h1 className="text-lg font-semibold tracking-tight text-ink">{t('notFound.title')}</h1>
        <p className="text-xs leading-relaxed text-ink-muted">{t('notFound.description')}</p>
        <p className="break-all font-mono text-2xs text-ink-faint">{location.pathname}</p>
      </div>

      <div className="flex flex-wrap items-center justify-center gap-2">
        {standalone && !user ? (
          <>
            <Link to="/" className={primaryLink}>
              {t('notFound.home')}
            </Link>
            <Link to="/login" className={secondaryLink}>
              {t('landing.cta')}
            </Link>
          </>
        ) : (
          <Link to="/app" className={primaryLink}>
            {t('notFound.toDashboard')}
          </Link>
        )}
        {canGoBack && (
          <Button variant="secondary" onClick={() => navigate(-1)}>
            <ArrowLeft className="h-3.5 w-3.5" aria-hidden />
            {t('notFound.back')}
          </Button>
        )}
      </div>

      {/* Komut paleti yalnizca kabuk icinde vardir. */}
      {!standalone && (
        <div className="flex flex-col items-center gap-2 border-t border-line pt-4">
          <p className="text-2xs text-ink-faint">{t('notFound.paletteHint')}</p>
          <Button size="sm" variant="ghost" onClick={openCommandPalette}>
            <Search className="h-3.5 w-3.5" aria-hidden />
            {t('notFound.openPalette')}
            <kbd className="rounded-sm border border-line px-1 font-mono text-2xs text-ink-faint">
              {commandModifierLabel()}K
            </kbd>
          </Button>
        </div>
      )}
    </div>
  )
}

export default function NotFoundPage({ standalone = false }: { standalone?: boolean }) {
  if (standalone) {
    return (
      <div className="grid min-h-full place-items-center bg-canvas px-4 py-10">
        <Panel className="w-full max-w-md">
          <PanelBody className="p-6">
            <NotFoundBody standalone />
          </PanelBody>
        </Panel>
      </div>
    )
  }
  return (
    <PageBody className="grid place-items-center">
      <NotFoundBody standalone={false} />
    </PageBody>
  )
}
