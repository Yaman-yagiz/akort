import { useTranslation } from 'react-i18next'
import { Badge } from '@/components/ui'
import type { EvaluationRunSummary } from '@/hooks/queries'
import { formatDecimal } from '@/lib/format'
import { metricLabel } from '@/lib/metrics'

/**
 * Degerlendirme durumu, cevrilmis (UX-8). Liste ve detay `completed` /
 * `failed` gibi ham Ingilizce degerler gosteriyordu. Durum kumesi egitim
 * isleriyle ayni oldugu icin ayni ceviriler kullanilir.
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
 * Baslik metrigi (sunucu belirler; terfi kapisiyla ayni kural). Tamamlanmis
 * ama metrik uretmemis degerlendirme "olculmedi" der, uydurulmaz.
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
