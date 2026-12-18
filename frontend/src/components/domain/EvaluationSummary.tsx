import { useTranslation } from 'react-i18next'
import { Badge } from '@/components/ui'
import type { EvaluationRunSummary } from '@/hooks/queries'
import { formatDecimal } from '@/lib/format'
import { metricLabel } from '@/lib/metrics'

/**
 * Evaluation status, translated (UX-8). The list and detail showed raw English
 * values like `completed` / `failed`. Since the set of statuses is the same as
 * for training jobs, the same translations are used.
 */
export function EvaluationStatusBadge({ status }: { status: string }) {
  const { t } = useTranslation()
  const tone =
    status === 'completed'
      ? 'ok'
      : status === 'failed'
        ? 'danger'
        : status === 'running'
          ? 'signal'
          : 'neutral'
  return (
    <Badge tone={tone}>
      {status === 'running' && (
        <span className="h-1.5 w-1.5 animate-pulse-soft rounded-full bg-current" aria-hidden />
      )}
      {t(`training.statuses.${status}` as never, { defaultValue: status })}
    </Badge>
  )
}

/**
 * Headline metric (set by the server; same rule as the promote gate). A completed
 * evaluation that produced no metric says "not measured"; nothing is made up.
 */
export function HeadlineMetric({
  metric,
  status,
}: {
  metric: EvaluationRunSummary['headline_metric']
  status: string
}) {
  const { t } = useTranslation()
  if (!metric) {
    return (
      <span className="text-2xs text-ink-faint">
        {status === 'completed' ? t('runDetail.notMeasured') : '—'}
      </span>
    )
  }
  return (
    <span className="font-mono text-xs tabular-nums">
      <span className="text-ink-muted">{metricLabel(metric.key)}</span>{' '}
      <span className="text-ink">{formatDecimal(metric.value, 4)}</span>
    </span>
  )
}
