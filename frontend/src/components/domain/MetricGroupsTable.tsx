import { useTranslation } from 'react-i18next'
import { Badge } from '@/components/ui'
import { formatMetricNumber } from '@/components/charts/MetricChart'
import { lowerIsBetter, metricGroup, type MetricGroup } from '@/lib/metrics'
import { cn } from '@/lib/utils'
import { dedupeMetrics } from './lifecycle'

const ORDER: MetricGroup[] = ['evaluation', 'training', 'system']

/**
 * Grouped table of metrics (Evaluation / Training / System).
 *
 * The model version page dumped 46 raw metrics in one list; the primary metric
 * and `train/total_flos` had the same weight.
 */
export function MetricGroupsTable({
  metrics,
  primaryKey,
}: {
  metrics: Record<string, number>
  primaryKey?: string | null
}) {
  const { t } = useTranslation()
  const rows = dedupeMetrics(metrics)
  const groups: Record<MetricGroup, Array<[string, number]>> = {
    evaluation: [],
    training: [],
    system: [],
  }
  for (const row of rows) groups[metricGroup(row[0])].push(row)
  // The primary metric comes first in its group.
  for (const group of ORDER) {
    groups[group].sort((a, b) => Number(b[0] === primaryKey) - Number(a[0] === primaryKey))
  }

  return (
    <div className="grid gap-x-6 gap-y-4 lg:grid-cols-3" data-testid="metric-groups">
      {ORDER.map((group) =>
        groups[group].length === 0 ? null : (
          <section key={group} aria-label={t(`flows.metrics.groups.${group}`)} className="min-w-0">
            <h3 className="label-caps mb-1.5">
              {t(`flows.metrics.groups.${group}`)} ({groups[group].length})
            </h3>
            {/* The name takes all remaining width and is cut only if it does not fit; the
                value stays fixed on the right. The name cell used to be squeezed to the
                minimum width with `max-w-0`, and names read as "t…", "e…". */}
            <dl className="divide-y divide-line text-xs">
              {groups[group].map(([key, value]) => {
                const direction = lowerIsBetter(key)
                  ? t('flows.metrics.lowerBetter')
                  : t('flows.metrics.higherBetter')
                return (
                  <div
                    key={key}
                    className={cn(
                      'grid grid-cols-[minmax(0,1fr)_auto] items-baseline gap-3 px-1 py-1.5',
                      key === primaryKey && 'rounded-panel bg-signal/5',
                    )}
                    data-primary={key === primaryKey || undefined}
                  >
                    <dt className="flex min-w-0 items-center gap-1.5 font-mono text-2xs text-ink-muted">
                      <span className="truncate" title={key}>
                        {key}
                      </span>
                      {key === primaryKey && (
                        <Badge tone="signal" className="shrink-0">
                          {t('flows.metrics.primaryBadge')}
                        </Badge>
                      )}
                    </dt>
                    <dd
                      className="whitespace-nowrap text-right font-mono text-xs tabular-nums text-ink"
                      title={String(value)}
                    >
                      {/* Very large numbers (train/total_flos ~3e15) use scientific notation. */}
                      {formatMetricNumber(value)}
                      {group !== 'system' && (
                        <span
                          className="ml-1 text-ink-faint"
                          role="img"
                          aria-label={direction}
                          title={direction}
                        >
                          {lowerIsBetter(key) ? '↓' : '↑'}
                        </span>
                      )}
                    </dd>
                  </div>
                )
              })}
            </dl>
          </section>
        ),
      )}
    </div>
  )
}
