import { ArrowDown, ArrowUp } from 'lucide-react'
import { useTranslation } from 'react-i18next'
import { formatDecimal } from '@/lib/format'
import { metricLabel, type PrimaryMetric } from '@/lib/metrics'
import { cn } from '@/lib/utils'

/**
 * Primary metric cell: short name, value and direction arrow.
 *
 * The direction comes FROM THE SERVER (`lower_is_better`); the UI does not
 * guess it from the key name. If not measured it says "not measured" instead
 * of a made-up value.
 */
export function PrimaryMetricValue({
  metric,
  className,
  showKey = true,
}: {
  metric: PrimaryMetric | null | undefined
  className?: string
  showKey?: boolean
}) {
  const { t } = useTranslation()
  if (!metric || typeof metric.key !== 'string') {
    return (
      <span className={cn('text-2xs text-ink-faint', className)}>
        {t('insights.metric.notMeasured')}
      </span>
    )
  }
  const direction = metric.lower_is_better
    ? t('insights.metric.lowerIsBetter')
    : t('insights.metric.higherIsBetter')
  const Arrow = metric.lower_is_better ? ArrowDown : ArrowUp
  return (
    <span
      className={cn('inline-flex items-baseline gap-1.5 whitespace-nowrap', className)}
      title={`${metric.key} · ${direction}`}
    >
      {showKey && (
        <span className="max-w-36 truncate font-mono text-2xs text-ink-faint">
          {metricLabel(metric.key)}
        </span>
      )}
      <span className="font-mono text-xs tabular-nums text-ink">
        {formatDecimal(metric.value, 4)}
      </span>
      <Arrow className="h-3 w-3 shrink-0 self-center text-ink-faint" aria-hidden />
      <span className="sr-only">{direction}</span>
    </span>
  )
}
