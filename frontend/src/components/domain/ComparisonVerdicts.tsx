import { Pin } from 'lucide-react'
import { useTranslation } from 'react-i18next'
import { seriesColor } from '@/components/charts/MetricChart'
import { Alert, Badge, Button, Panel, PanelBody, PanelHeader } from '@/components/ui'
import { formatDecimal, shortId } from '@/lib/format'
import type { CompareVerdict, RunComparison } from '@/lib/types'

type Cell = RunComparison['metrics'][number]['cells'][number]

function verdictTone(cell: Cell): 'ok' | 'danger' | 'neutral' | 'warn' | 'outline' {
  if (cell.verdict === 'baseline') return 'outline'
  if (cell.verdict === 'distinguishable') return cell.candidate_better ? 'ok' : 'danger'
  if (cell.verdict === 'not_comparable') return 'warn'
  return 'neutral'
}

function verdictKey(cell: Cell): string {
  if (cell.verdict === 'distinguishable') return cell.candidate_better ? 'better' : 'worse'
  return cell.verdict as CompareVerdict
}

function signed(value: number | null | undefined): string {
  if (value === null || value === undefined) return '—'
  return `${value > 0 ? '+' : ''}${formatDecimal(value, 3)}`
}

/**
 * Confidence intervals of all runs on the SAME scale: overlap is visible.
 *
 * The table carries the same information as numbers (table view for
 * accessibility); the strip only exists to show overlap at a glance.
 */
function IntervalStrip({ cells, order }: { cells: Cell[]; order: string[] }) {
  const bounds = cells.flatMap((cell) => (cell.ci ? cell.ci : []))
  if (bounds.length < 2) return <span className="text-2xs text-ink-faint">—</span>
  const low = Math.min(...bounds)
  const high = Math.max(...bounds)
  const span = high - low || 1
  const width = 160
  const rowHeight = 10
  const x = (value: number) => 4 + ((value - low) / span) * (width - 8)
  return (
    <svg
      width={width}
      height={rowHeight * cells.length + 4}
      role="img"
      aria-label="interval strip"
      className="overflow-visible"
    >
      {cells.map((cell, row) => {
        if (!cell.ci || cell.value === null) return null
        const color = seriesColor(order.indexOf(cell.job_id))
        const y = 2 + row * rowHeight + rowHeight / 2
        return (
          <g key={cell.job_id}>
            <title>
              {`${formatDecimal(cell.value, 4)} [${formatDecimal(cell.ci[0], 4)}, ${formatDecimal(cell.ci[1], 4)}]`}
            </title>
            {/* Wide click area: the mark is 2px, the target is the row height. */}
            <rect x={0} y={y - rowHeight / 2} width={width} height={rowHeight} fill="transparent" />
            <line
              x1={x(cell.ci[0])}
              x2={x(cell.ci[1])}
              y1={y}
              y2={y}
              stroke={color}
              strokeWidth={2}
              strokeLinecap="round"
            />
            <circle
              cx={x(cell.value)}
              cy={y}
              r={4}
              fill={color}
              stroke="hsl(var(--surface))"
              strokeWidth={2}
            />
          </g>
        )
      })}
    </svg>
  )
}

/**
 * The answer to "Is this difference real?".
 *
 * For each metric, a verdict against the reference run: distinguishable
 * (better / worse), indistinguishable, not comparable, no interval.
 * A winner is named ONLY when the interval of the paired (per-sample)
 * difference excludes zero; that interval is shown under the verdict. A metric
 * without per-sample scores keeps the older rule (intervals must not overlap)
 * and the verdict's tooltip says why. "Indistinguishable" does not mean
 * "no difference"; it says this data cannot separate them.
 */
export function ComparisonVerdicts({
  data,
  names,
  onBaselineChange,
}: {
  data: RunComparison
  names: Record<string, string>
  onBaselineChange: (jobId: string) => void
}) {
  const { t } = useTranslation()
  const order = data.runs.map((run) => run.job_id)
  const missing = data.runs.filter((run) => !run.evaluation)

  return (
    <Panel>
      <PanelHeader
        title={t('compare.title')}
        description={t('compare.hint')}
        actions={
          <div className="flex flex-wrap items-center gap-1.5">
            <Badge tone={data.same_split ? 'ok' : 'warn'} data-testid="same-split">
              {data.same_split ? t('compare.sameSplit') : t('compare.differentSplit')}
            </Badge>
            <Badge tone={data.suite_version ? 'outline' : 'warn'}>
              {data.suite_version
                ? `${t('evidence.suiteVersion')}: ${data.suite_version}`
                : t('compare.noCommonSuite')}
            </Badge>
          </div>
        }
      />
      <PanelBody className="space-y-3">
        {missing.length > 0 && (
          <Alert tone="info">
            {t('compare.notEvaluated', { names: missing.map((run) => run.name).join(', ') })}
          </Alert>
        )}
        {data.metrics.length === 0 ? (
          <p className="text-xs text-ink-faint">{t('compare.noMetrics')}</p>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-xs">
              <thead>
                <tr className="border-b border-line text-left">
                  <th className="label-caps px-2 py-2">{t('training.metrics')}</th>
                  {data.runs.map((run, index) => (
                    <th key={run.job_id} className="px-2 py-2 font-normal">
                      <div className="flex items-center gap-1.5">
                        <span
                          className="h-2.5 w-2.5 shrink-0 rounded-xs"
                          style={{ background: seriesColor(index) }}
                        />
                        <span className="truncate text-ink">{names[run.job_id] ?? run.name}</span>
                        {run.job_id === data.baseline_job_id ? (
                          <Badge tone="outline">
                            <Pin className="h-3 w-3" />
                            {t('compare.baseline')}
                          </Badge>
                        ) : (
                          <Button
                            size="sm"
                            variant="ghost"
                            className="h-6 px-1.5 text-2xs"
                            onClick={() => onBaselineChange(run.job_id)}
                          >
                            {t('compare.makeBaseline')}
                          </Button>
                        )}
                      </div>
                      <div className="font-mono text-2xs text-ink-faint">
                        {shortId(run.split_hash, 10) || '—'}
                      </div>
                    </th>
                  ))}
                  <th className="label-caps px-2 py-2">{t('compare.intervals')}</th>
                </tr>
              </thead>
              <tbody>
                {data.metrics.map((metric) => (
                  <tr key={metric.metric} className="border-b border-line/60 align-top">
                    <td className="px-2 py-2 font-mono text-2xs text-ink-muted">
                      {metric.metric}
                      {metric.lower_is_better && <span className="ml-1 text-ink-faint">↓</span>}
                    </td>
                    {metric.cells.map((cell) => (
                      <td
                        key={cell.job_id}
                        className="px-2 py-2"
                        data-testid={`cell-${metric.metric}-${cell.job_id}`}
                      >
                        <div className="tabular-nums text-ink">{formatDecimal(cell.value, 4)}</div>
                        <div className="tabular-nums text-2xs text-ink-faint">
                          {cell.ci
                            ? `[${formatDecimal(cell.ci[0], 3)}, ${formatDecimal(cell.ci[1], 3)}]`
                            : t('compare.noInterval')}
                        </div>
                        <Badge
                          tone={verdictTone(cell)}
                          className="mt-1"
                          title={
                            cell.reason ??
                            (cell.paired_unavailable
                              ? t(`compare.pairedUnavailable.${cell.paired_unavailable}`)
                              : undefined)
                          }
                        >
                          {t(`compare.verdict.${verdictKey(cell)}`)}
                        </Badge>
                        {cell.method === 'paired_bootstrap' && cell.difference_ci && (
                          <div
                            className="mt-1 tabular-nums text-2xs text-ink-muted"
                            title={t('compare.pairedHint', { count: cell.pairs ?? 0 })}
                            data-testid={`paired-${metric.metric}-${cell.job_id}`}
                          >
                            {t('compare.pairedDifference', {
                              difference: signed(cell.difference),
                              low: signed(cell.difference_ci[0]),
                              high: signed(cell.difference_ci[1]),
                            })}
                          </div>
                        )}
                      </td>
                    ))}
                    <td className="px-2 py-2">
                      <IntervalStrip cells={metric.cells} order={order} />
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </PanelBody>
    </Panel>
  )
}
