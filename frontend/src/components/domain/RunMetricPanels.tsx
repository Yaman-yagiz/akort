import { useTranslation } from 'react-i18next'
import { MetricChart, formatMetricNumber, type ChartSeries } from '@/components/charts/MetricChart'
import { Badge, CollapsiblePanel, EmptyState, Panel, PanelBody, PanelHeader } from '@/components/ui'
import { formatDecimal } from '@/lib/format'
import { metricLabel, type PrimaryMetric } from '@/lib/metrics'
import { cn } from '@/lib/utils'
import { GROUP_ORDER } from './lifecycle'
import { planRunCharts } from './runCharts'

/**
 * A single-point series does not show as a line (on short runs the last evaluation
 * is a single measurement). The measured value is written instead of an empty chart.
 */
function SeriesView({
  series,
  xLabel,
  height,
}: {
  series: ChartSeries[]
  xLabel: string
  height: number
}) {
  const { t } = useTranslation()
  if (series.every((item) => item.points.length <= 1)) {
    return (
      <dl className="flex flex-wrap gap-x-6 gap-y-2 py-2">
        {series.map((item) => {
          const point = item.points[0]
          return (
            <div key={item.key}>
              {series.length > 1 && (
                <dt className="font-mono text-2xs text-ink-muted">{item.key}</dt>
              )}
              <dd className="font-mono text-lg tabular-nums text-ink">
                {Math.abs(point?.value ?? 0) >= 1e6
                  ? formatMetricNumber(point?.value)
                  : formatDecimal(point?.value ?? null, 4)}
                {point && (
                  <span className="ml-2 text-2xs text-ink-faint">
                    {t('flows.metrics.singlePoint', { step: point.step })}
                  </span>
                )}
              </dd>
            </div>
          )
        })}
      </dl>
    )
  }
  return <MetricChart series={series} xLabel={xLabel} height={height} />
}

/**
 * Run charts, grouped (R8a): primary metric first and highlighted;
 * Evaluation / Training / System as separate panels, System closed by default.
 * Each group is small multiples: series with different scales are not squeezed
 * onto the same axis.
 */
export function RunMetricPanels({
  series,
  primary,
  xLabel,
}: {
  series: ChartSeries[]
  primary: PrimaryMetric | null | undefined
  xLabel: string
}) {
  const { t } = useTranslation()
  const split = planRunCharts(series, primary?.key)
  const primaryIsLoss = split.primaryWithLoss
  const showLossPanel = !primaryIsLoss && split.loss.length > 0
  const latest = split.primary?.points.at(-1)?.value ?? primary?.value

  if (series.length === 0) {
    return (
      <Panel className="lg:col-span-2">
        <EmptyState title={t('app.empty')} description={t('flows.metrics.empty')} />
      </Panel>
    )
  }

  return (
    <>
      {split.primary && (
        <Panel
          className={cn('border-signal/40', !showLossPanel && 'lg:col-span-2')}
          data-testid="primary-metric-panel"
        >
          <PanelHeader
            title={t('flows.metrics.primary', { key: metricLabel(split.primary.key) })}
            description={`${formatDecimal(latest ?? null, 4)} · ${
              primary?.lower_is_better
                ? t('flows.metrics.lowerBetter')
                : t('flows.metrics.higherBetter')
            }`}
            actions={<Badge tone="signal">{t('flows.metrics.primaryBadge')}</Badge>}
          />
          <PanelBody>
            <SeriesView
              series={primaryIsLoss ? [split.primary, ...split.loss] : [split.primary]}
              xLabel={xLabel}
              height={260}
            />
          </PanelBody>
        </Panel>
      )}

      {showLossPanel && (
        <Panel className={cn(!split.primary && 'lg:col-span-2')}>
          <PanelHeader title={t('training.loss')} />
          <PanelBody>
            <SeriesView series={split.loss} xLabel={xLabel} height={260} />
          </PanelBody>
        </Panel>
      )}

      {GROUP_ORDER.map((group) => {
        const charts = split.charts[group]
        const count = charts.reduce((total, chart) => total + chart.length, 0)
        if (count === 0) return null
        return (
          <CollapsiblePanel
            key={group}
            className="lg:col-span-2"
            defaultOpen={group !== 'system'}
            title={`${t(`flows.metrics.groups.${group}`)} (${count})`}
            description={group === 'system' ? t('flows.metrics.systemHint') : undefined}
          >
            <PanelBody
              className="grid gap-3 md:grid-cols-2 xl:grid-cols-3"
              data-testid={`metric-group-${group}`}
            >
              {charts.map((chart) => {
                const caption = chart.map((item) => item.key).join(' · ')
                // Several series on the same scale (0..1 ratios) get a wide chart.
                const wide = chart.length > 1
                return (
                  <figure
                    key={caption}
                    className={cn(
                      'rounded-panel border border-line p-2',
                      wide && 'md:col-span-2 xl:col-span-3',
                    )}
                    data-testid="metric-chart"
                    data-series={chart.map((item) => item.key).join(',')}
                  >
                    <figcaption className="mb-1 truncate font-mono text-2xs text-ink-muted">
                      {caption}
                    </figcaption>
                    <SeriesView series={chart} xLabel={xLabel} height={wide ? 220 : 140} />
                  </figure>
                )
              })}
            </PanelBody>
          </CollapsiblePanel>
        )
      })}
    </>
  )
}
