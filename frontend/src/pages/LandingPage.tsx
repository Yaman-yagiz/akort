import {
  Database,
  FileCheck2,
  Gauge,
  PackageOpen,
  ScrollText,
  ShieldCheck,
  Activity,
} from 'lucide-react'
import { useEffect, useState } from 'react'
import { useTranslation } from 'react-i18next'
import { Link } from 'react-router-dom'
import { LanguageSwitcher } from '@/components/layout/LanguageSwitcher'
import { Badge, Panel, PanelBody } from '@/components/ui'
import { useApiDocsAvailable } from '@/hooks/queries'

interface PublicStatus {
  status: string
  checks: Record<string, boolean>
}

const CAPABILITIES = [
  {
    icon: Database,
    titleKey: 'landing.capabilities.dataTitle',
    bodyKey: 'landing.capabilities.dataBody',
  },
  {
    icon: Activity,
    titleKey: 'landing.capabilities.trainTitle',
    bodyKey: 'landing.capabilities.trainBody',
  },
  {
    icon: Gauge,
    titleKey: 'landing.capabilities.vramTitle',
    bodyKey: 'landing.capabilities.vramBody',
  },
  {
    icon: FileCheck2,
    titleKey: 'landing.capabilities.evalTitle',
    bodyKey: 'landing.capabilities.evalBody',
  },
  {
    icon: PackageOpen,
    titleKey: 'landing.capabilities.exportTitle',
    bodyKey: 'landing.capabilities.exportBody',
  },
  {
    icon: ScrollText,
    titleKey: 'landing.capabilities.auditTitle',
    bodyKey: 'landing.capabilities.auditBody',
  },
] as const

export default function LandingPage() {
  const { t } = useTranslation()
  const apiDocs = useApiDocsAvailable()
  const [health, setHealth] = useState<PublicStatus | null>(null)
  // If the health endpoint cannot be reached (API down, proxy 502), the badge used to
  // show "Yukleniyor" forever; now it says it cannot be reached.
  const [unreachable, setUnreachable] = useState(false)

  useEffect(() => {
    // The infrastructure pulse is shown even when not signed in (Section 14.2).
    // The page keeps working even if the response comes in an unexpected shape.
    fetch('/health/ready')
      .then((response) => response.json())
      .then((body: unknown) => {
        const payload = body as PublicStatus | null
        const valid = Boolean(payload?.checks && typeof payload.checks === 'object')
        setHealth(valid ? payload : null)
        setUnreachable(!valid)
      })
      .catch(() => {
        setHealth(null)
        setUnreachable(true)
      })
  }, [])

  const checks = Object.entries(health?.checks ?? {})

  return (
    <div className="min-h-full bg-canvas">
      <div className="pointer-events-none absolute inset-x-0 top-0 h-[420px] bg-grid bg-grid opacity-[0.35]" />

      <header className="relative border-b border-line/60">
        <div className="mx-auto flex max-w-6xl items-center justify-between px-6 py-4">
          <div className="flex items-center gap-2.5">
            <div className="grid h-9 w-9 place-items-center rounded-panel bg-signal/12 ring-1 ring-signal/30">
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
            <div>
              <p className="text-sm font-semibold tracking-tight text-ink">{t('app.name')}</p>
              <p className="text-2xs text-ink-faint">{t('app.tagline')}</p>
            </div>
          </div>
          <div className="flex items-center gap-3">
            <LanguageSwitcher />
            <Link
              to="/login"
              className="inline-flex h-9 items-center rounded-panel bg-signal px-4 text-sm font-medium text-signal-ink transition-colors hover:bg-signal/90"
            >
              {t('landing.cta')}
            </Link>
          </div>
        </div>
      </header>

      <main className="relative mx-auto max-w-6xl px-6 pb-20">
        <section className="py-16 sm:py-24">
          <h1 className="max-w-3xl text-3xl font-semibold leading-tight tracking-tight text-ink sm:text-5xl">
            {t('landing.heroTitle')}
          </h1>
          <p className="mt-5 max-w-2xl text-sm leading-relaxed text-ink-muted sm:text-base">
            {t('landing.heroSubtitle')}
          </p>
          <div className="mt-8 flex flex-wrap items-center gap-3">
            <Link
              to="/login"
              className="inline-flex h-11 items-center rounded-panel bg-signal px-6 text-sm font-medium text-signal-ink transition-colors hover:bg-signal/90"
            >
              {t('landing.cta')}
            </Link>
            {/* Docs may be off in prod (API_DOCS_ENABLED): the link does not lead to a 404. */}
            {apiDocs && (
              <a
                href="/api/docs"
                className="inline-flex h-11 items-center rounded-panel border border-line px-6 text-sm text-ink-muted transition-colors hover:border-line-strong hover:text-ink"
              >
                {t('settings.apiDocs')}
              </a>
            )}
          </div>

          <div className="mt-10 grid gap-3 sm:grid-cols-3">
            <Panel className="px-4 py-3">
              <p className="label-caps">{t('landing.gpuLabel')}</p>
              {/* We do NOT write a FIXED card name here: the platform has no target
                  hardware; it adapts to the machine it runs on.
                  The measured hardware is shown separately on the Hardware page after
                  sign-in; this page comes BEFORE authentication and does not
                  publish the machine's specifications to the outside. */}
              <p className="mt-1 text-sm text-ink">{t('landing.gpuValue')}</p>
            </Panel>
            <Panel className="px-4 py-3">
              <p className="label-caps">{t('landing.liveStatus')}</p>
              <div className="mt-1.5 flex flex-wrap gap-1.5">
                {checks.length > 0 ? (
                  checks.map(([name, ok]) => (
                    <Badge key={name} tone={ok ? 'ok' : 'danger'}>
                      {name}
                    </Badge>
                  ))
                ) : unreachable ? (
                  <Badge tone="danger">{t('landing.statusUnreachable')}</Badge>
                ) : (
                  <Badge tone="neutral">{t('app.loading')}</Badge>
                )}
              </div>
            </Panel>
            <Panel className="px-4 py-3">
              <p className="label-caps">{t('landing.providerLabel')}</p>
              {/* It used to show a fixed "local-docker / mock", even when the running stack
                  was local-process. The provider is not published before sign-in
                  (like the GPU card); after sign-in the Infrastructure page shows the
                  measured value. */}
              <p className="mt-1 text-sm text-ink">{t('app.computeProviderPublic')}</p>
            </Panel>
          </div>
        </section>

        <section className="py-8">
          <h2 className="text-sm font-semibold uppercase tracking-[0.14em] text-ink-faint">
            {t('landing.capabilitiesTitle')}
          </h2>
          <div className="mt-5 grid gap-3 sm:grid-cols-2 lg:grid-cols-3">
            {CAPABILITIES.map((capability) => (
              <Panel
                key={capability.titleKey}
                className="transition-colors hover:border-line-strong"
              >
                <PanelBody>
                  <capability.icon className="h-5 w-5 text-signal" aria-hidden />
                  <h3 className="mt-3 text-sm font-medium text-ink">
                    {t(capability.titleKey as never)}
                  </h3>
                  <p className="mt-1.5 text-xs leading-relaxed text-ink-muted">
                    {t(capability.bodyKey as never)}
                  </p>
                </PanelBody>
              </Panel>
            ))}
          </div>
        </section>

        <section className="grid gap-4 py-8 lg:grid-cols-2">
          <Panel>
            <PanelBody>
              <h2 className="text-sm font-semibold text-ink">{t('landing.architectureTitle')}</h2>
              <p className="mt-2 text-xs leading-relaxed text-ink-muted">
                {t('landing.architectureBody')}
              </p>
              <div className="mt-4 space-y-2 font-mono text-2xs text-ink-faint">
                {[
                  'Frontend (SPA) → FastAPI',
                  'FastAPI → PostgreSQL · Redis · MinIO · MLflow',
                  'Redis (arq) → worker-gpu (GPU_WORKER_MAX_JOBS, bellek defteri) · worker-cpu',
                  'worker-gpu → training container (allowlist image)',
                ].map((line) => (
                  <p
                    key={line}
                    className="rounded-sm border border-line bg-surface-sunken px-2.5 py-1.5"
                  >
                    {line}
                  </p>
                ))}
              </div>
            </PanelBody>
          </Panel>

          <Panel>
            <PanelBody>
              <div className="flex items-center gap-2">
                <ShieldCheck className="h-4 w-4 text-signal" aria-hidden />
                <h2 className="text-sm font-semibold text-ink">{t('landing.securityTitle')}</h2>
              </div>
              <ul className="mt-3 space-y-2.5">
                {(['noShell', 'secrets', 'audit', 'network'] as const).map((key) => (
                  <li key={key} className="flex gap-2 text-xs leading-relaxed text-ink-muted">
                    <span className="mt-1.5 h-1 w-1 shrink-0 rounded-full bg-signal" aria-hidden />
                    {t(`landing.security.${key}`)}
                  </li>
                ))}
              </ul>
            </PanelBody>
          </Panel>
        </section>
      </main>
    </div>
  )
}
