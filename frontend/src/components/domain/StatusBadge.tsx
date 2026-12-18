import { useTranslation } from 'react-i18next'
import { Badge } from '@/components/ui'
import type { JobStatus } from '@/lib/types'

const JOB_TONES: Record<JobStatus, 'neutral' | 'info' | 'signal' | 'ok' | 'danger' | 'warn'> = {
  queued: 'neutral',
  preparing: 'info',
  running: 'signal',
  completed: 'ok',
  failed: 'danger',
  cancelled: 'neutral',
  orphaned: 'warn',
}

export function JobStatusBadge({ status }: { status: JobStatus }) {
  const { t } = useTranslation()
  return (
    <Badge tone={JOB_TONES[status] ?? 'neutral'}>
      {status === 'running' && (
        <span className="h-1.5 w-1.5 animate-pulse-soft rounded-full bg-current" aria-hidden />
      )}
      {t(`training.statuses.${status}`)}
    </Badge>
  )
}

export function DatasetStatusBadge({ status }: { status: string }) {
  const { t } = useTranslation()
  const tone = (
    { ready: 'ok', invalid: 'danger', validating: 'info', uploading: 'neutral' } as const
  )[status as 'ready']
  return <Badge tone={tone ?? 'neutral'}>{t(`datasets.statuses.${status}` as never)}</Badge>
}

export function ModelStatusBadge({ status }: { status: string }) {
  const { t } = useTranslation()
  const tone = (
    { draft: 'neutral', validated: 'info', promoted: 'ok', archived: 'outline' } as const
  )[status as 'draft']
  return <Badge tone={tone ?? 'neutral'}>{t(`models.statuses.${status}` as never)}</Badge>
}

export function ExportStatusBadge({ status }: { status: string }) {
  const { t } = useTranslation()
  const tone = (
    {
      queued: 'neutral',
      preparing: 'info',
      running: 'signal',
      completed: 'ok',
      failed: 'danger',
      cancelled: 'outline',
    } as const
  )[status as 'queued']
  return <Badge tone={tone ?? 'neutral'}>{t(`exports.statuses.${status}` as never)}</Badge>
}

/** Records produced with the mock provider are clearly marked (Section 6.6). */
export function MockBadge() {
  const { t } = useTranslation()
  return (
    <Badge tone="warn" title={t('app.demoTooltip')}>
      {t('app.demoBadge')}
    </Badge>
  )
}

export function ClassificationBadge({ value }: { value: string }) {
  const { t } = useTranslation()
  const tone = (
    {
      public: 'neutral',
      internal: 'info',
      confidential: 'warn',
      restricted: 'danger',
    } as const
  )[value as 'public']
  return <Badge tone={tone ?? 'neutral'}>{t(`datasets.classifications.${value}` as never)}</Badge>
}
