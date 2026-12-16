import { useTranslation } from 'react-i18next'
import { Badge } from '@/components/ui'
import { formatMetricNumber } from '@/components/charts/MetricChart'
import { lowerIsBetter, metricGroup, type MetricGroup } from '@/lib/metrics'
import { cn } from '@/lib/utils'
import { dedupeMetrics } from './lifecycle'

const ORDER: MetricGroup[] = ['evaluation', 'training', 'system']

/**
 * Metriklerin gruplu tablosu (Degerlendirme / Egitim / Sistem).
 *
 * Model versiyonu sayfasi 46 ham metrigi tek listede dokuyordu; birincil
 * metrik ile `train/total_flos` ayni agirlikta duruyordu.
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
  // Birincil metrik kendi grubunun basinda.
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
            {/* Ad kalan tum genisligi alir ve yalnizca sigmazsa kesilir; deger sagda
                sabit. Eskiden ad hucresi `max-w-0` ile en kucuk genislige
                sikisiyor, adlar "t…", "e…" diye okunmuyordu. */}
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
                      {/* Cok buyuk sayilar (train/total_flos ~3e15) bilimsel yazilir. */}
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
