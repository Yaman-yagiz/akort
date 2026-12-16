import { Copy, ScrollText } from 'lucide-react'
import type { ReactNode } from 'react'
import { useTranslation } from 'react-i18next'
import { Link } from 'react-router-dom'
import { Alert, Button } from '@/components/ui'
import type { JobFailure, LogLine } from '@/lib/types'
import { FailureDetails } from './FailureDetails'
import { errorExcerpt, errorGuideKey } from './lifecycle'

/**
 * Basarisiz (ya da son-islemi dusmus) kosu karti: hata kodunun insan
 * dilinde nedeni, ne yapilacagi, log'dan alinti ve "Klonla ve duzelt".
 *
 * Eskiden yalnizca "Calisma zamani hatasi — Egitim calisma zamani
 * hatasiyla sonlandi." yaziyordu; kullanici nedeni loglarda aramak ve
 * formu bastan doldurmak zorundaydi.
 */
export function RunFailureCard({
  jobId,
  status,
  errorCode,
  errorMessage,
  failure,
  errorLines,
  tail,
  canTrain,
  onShowLogs,
  extraActions,
}: {
  jobId: string
  status: string
  errorCode: string | null
  errorMessage: string | null
  /** Ozet kodu ve ham cikti (sunucu `failure`); eski sunucuda yok. */
  failure?: JobFailure | null
  errorLines: LogLine[]
  tail: LogLine[]
  canTrain: boolean
  onShowLogs: () => void
  extraActions?: ReactNode
}) {
  const { t } = useTranslation()
  const code = errorCode ?? (status === 'orphaned' ? 'orphaned' : null)
  const guide = errorGuideKey(errorCode, status)
  // Egitim bitti ama sonrasi dustu: bu bir uyaridir, egitimin kendisi basarili.
  const completed = status === 'completed'
  const excerpt = errorExcerpt(errorLines, tail)
  const title = code
    ? t(`training.errorCodes.${code}` as never, { defaultValue: t('flows.failure.title') })
    : t('flows.failure.title')

  return (
    <Alert
      tone={completed ? 'warn' : 'danger'}
      title={title}
      className="items-start"
      actions={
        <>
          {canTrain && !completed && (
            <Link to={`/app/runs/new?from=${jobId}`}>
              <Button size="sm" variant="primary">
                <Copy className="h-3.5 w-3.5" />
                {t('flows.failure.clone')}
              </Button>
            </Link>
          )}
          {extraActions}
          <Button size="sm" variant="ghost" onClick={onShowLogs}>
            <ScrollText className="h-3.5 w-3.5" />
            {t('flows.failure.allLogs')}
          </Button>
        </>
      }
    >
      <div className="space-y-2" data-testid="run-failure">
        {/* Ozet arayuz dilinde; betigin bildirdigi hata ayri blokta, cevrilmeden. */}
        <FailureDetails failure={failure} errorMessage={errorMessage} />
        <dl className="grid gap-2 sm:grid-cols-2">
          <div>
            <dt className="label-caps">{t('flows.failure.cause')}</dt>
            <dd className="mt-0.5">{t(`flows.failure.guide.${guide}.cause`)}</dd>
          </div>
          <div>
            <dt className="label-caps">{t('flows.failure.fix')}</dt>
            <dd className="mt-0.5">{t(`flows.failure.guide.${guide}.fix`)}</dd>
          </div>
        </dl>
        {excerpt.length > 0 && (
          <figure>
            <figcaption className="label-caps">{t('flows.failure.excerpt')}</figcaption>
            <pre
              className="mt-1 max-h-48 overflow-auto whitespace-pre-wrap wrap-break-word rounded-panel border border-line bg-surface-sunken p-2 font-mono text-2xs leading-relaxed"
              aria-label={t('flows.failure.excerpt')}
            >
              {excerpt.map((line) => (
                <div
                  key={line.seq}
                  className={
                    line.level === 'ERROR' || line.level === 'CRITICAL'
                      ? 'text-danger'
                      : 'text-ink-muted'
                  }
                >
                  {line.message}
                </div>
              ))}
            </pre>
          </figure>
        )}
      </div>
    </Alert>
  )
}
