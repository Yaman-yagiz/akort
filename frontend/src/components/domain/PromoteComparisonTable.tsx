import { useTranslation } from 'react-i18next'
import { Badge } from '@/components/ui'
import { formatDecimal, formatPercent } from '@/lib/format'
import { metricLabel } from '@/lib/metrics'
import type { PairedUnavailableReason } from '@/lib/types'

interface LatencyCell {
  candidate: number
  incumbent: number
  delta: number
  relative: number | null
}

/** The promote gate's `comparison` block (backend `registry.evaluate_promote_gate`). */
export interface GateComparison {
  primary_metric?: string
  candidate?: number | null
  incumbent?: number | null
  incumbent_version_no?: number
  is_better?: boolean
  delta?: number
  latency?: { measured?: boolean } & Partial<Record<'p50_ms' | 'p95_ms' | 'mean_ms', LatencyCell>>
  significance?: {
    sample_count?: number
    underpowered?: boolean
    minimum_detectable_difference?: number
    below_detectable?: boolean
    candidate_interval?: [number, number] | null
    incumbent_interval?: [number, number] | null
    intervals_overlap?: boolean
    /** Interval of candidate − promoted over the same gold set samples (backend `paired.py`). */
    paired?: {
      difference: number
      ci: [number, number]
      pairs: number
      distinguishable: boolean
    }
    paired_unavailable?: PairedUnavailableReason
    /** The backend's one answer to "is the difference noise?"; older gate results lack it. */
    noise?: boolean
  }
}

function signed(value: number | null | undefined, digits = 4): string {
  if (value === null || value === undefined) return '—'
  return `${value > 0 ? '+' : ''}${formatDecimal(value, digits)}`
}

function interval(value: [number, number] | null | undefined): string {
  if (!value) return '—'
  // In Turkish the decimal separator is a comma: the interval ends are separated by a dash.
  return `${formatDecimal(value[0], 4)} – ${formatDecimal(value[1], 4)}`
}

/**
 * The comparison in the promote dialog, as a readable table (R12a).
 *
 * It used to print `JSON.stringify(gate.comparison)`. The verdict says
 * "better/worse" only if the difference is told apart from noise; otherwise it
 * says so (product principle: is the difference real). The backend decides
 * (`significance.noise`): by the interval of the paired, per-sample difference
 * when there is one, else by the older overlap and detectable-difference signals.
 */
export function PromoteComparisonTable({ comparison }: { comparison: GateComparison }) {
  const { t } = useTranslation()
  if (!comparison.primary_metric) return null
  const significance = comparison.significance ?? {}
  const noise =
    significance.noise ?? Boolean(significance.below_detectable || significance.intervals_overlap)
  const verdict =
    comparison.is_better === undefined
      ? null
      : comparison.delta === 0
        ? { tone: 'neutral' as const, label: t('flows.promote.noDifference') }
        : noise
          ? { tone: 'warn' as const, label: t('flows.promote.noise') }
          : comparison.is_better
            ? { tone: 'ok' as const, label: t('flows.promote.better') }
            : { tone: 'danger' as const, label: t('flows.promote.worse') }
  const latency = comparison.latency ?? {}
  const latencyRows = (['p50_ms', 'p95_ms', 'mean_ms'] as const).filter((key) => latency[key])
  const incumbentHeader =
    comparison.incumbent_version_no !== undefined
      ? t('flows.promote.incumbentVersion', { version: comparison.incumbent_version_no })
      : t('flows.promote.incumbent')

  return (
    <div className="space-y-2" data-testid="promote-comparison">
      <div className="overflow-x-auto rounded-panel border border-line">
        <table className="w-full text-xs">
          <caption className="sr-only">{t('flows.promote.caption')}</caption>
          <thead className="bg-surface-sunken text-left">
            <tr>
              <th scope="col" className="label-caps px-3 py-2">
                {t('flows.promote.metric')}
              </th>
              <th scope="col" className="label-caps px-3 py-2 text-right">
                {t('flows.promote.candidate')}
              </th>
              <th scope="col" className="label-caps px-3 py-2 text-right">
                {incumbentHeader}
              </th>
              <th scope="col" className="label-caps px-3 py-2 text-right">
                {t('flows.promote.delta')}
              </th>
              <th scope="col" className="label-caps px-3 py-2">
                {t('flows.promote.verdict')}
              </th>
            </tr>
          </thead>
          <tbody className="divide-y divide-line font-mono tabular-nums">
            <tr>
              <th scope="row" className="px-3 py-2 text-left font-medium text-ink">
                {metricLabel(comparison.primary_metric)}
              </th>
              <td className="px-3 py-2 text-right text-ink">
                {formatDecimal(comparison.candidate ?? null, 4)}
              </td>
              <td className="px-3 py-2 text-right text-ink-muted">
                {formatDecimal(comparison.incumbent ?? null, 4)}
              </td>
              <td className="px-3 py-2 text-right">{signed(comparison.delta)}</td>
              <td className="px-3 py-2 font-sans">
                {verdict ? <Badge tone={verdict.tone}>{verdict.label}</Badge> : '—'}
              </td>
            </tr>
            {(significance.candidate_interval || significance.incumbent_interval) && (
              <tr>
                <th scope="row" className="px-3 py-2 text-left font-normal text-ink-muted">
                  {t('evaluations.judgeInterval')}
                </th>
                <td className="px-3 py-2 text-right">
                  {interval(significance.candidate_interval)}
                </td>
                <td className="px-3 py-2 text-right">
                  {interval(significance.incumbent_interval)}
                </td>
                <td className="px-3 py-2 text-right">—</td>
                <td className="px-3 py-2 font-sans text-ink-muted">
                  {significance.intervals_overlap === undefined
                    ? '—'
                    : significance.intervals_overlap
                      ? t('flows.promote.overlap')
                      : t('flows.promote.noOverlap')}
                </td>
              </tr>
            )}
            {significance.paired && (
              <tr data-testid="promote-paired">
                <th scope="row" className="px-3 py-2 text-left font-normal text-ink-muted">
                  {t('flows.promote.pairedDifference')}
                </th>
                <td colSpan={2} className="px-3 py-2 text-right">
                  {interval(significance.paired.ci)}
                </td>
                <td className="px-3 py-2 text-right">{signed(significance.paired.difference)}</td>
                <td className="px-3 py-2 font-sans text-ink-muted">
                  {significance.paired.distinguishable
                    ? t('flows.promote.pairedExcludesZero', { count: significance.paired.pairs })
                    : t('flows.promote.pairedIncludesZero', { count: significance.paired.pairs })}
                </td>
              </tr>
            )}
            {latency.measured ? (
              latencyRows.map((key) => {
                const cell = latency[key]!
                return (
                  <tr key={key}>
                    <th scope="row" className="px-3 py-2 text-left font-normal text-ink-muted">
                      {t(`flows.promote.latency.${key}`)}
                    </th>
                    <td className="px-3 py-2 text-right">{formatDecimal(cell.candidate, 1)}</td>
                    <td className="px-3 py-2 text-right">{formatDecimal(cell.incumbent, 1)}</td>
                    <td className="px-3 py-2 text-right">{signed(cell.delta, 1)}</td>
                    <td className="px-3 py-2 font-sans text-ink-muted">
                      {cell.relative === null ? '—' : formatPercent(cell.relative, 1)}
                    </td>
                  </tr>
                )
              })
            ) : (
              <tr>
                <th scope="row" className="px-3 py-2 text-left font-normal text-ink-muted">
                  {t('flows.promote.latency.title')}
                </th>
                <td colSpan={4} className="px-3 py-2 font-sans text-ink-faint">
                  {t('runDetail.notMeasured')}
                </td>
              </tr>
            )}
          </tbody>
        </table>
      </div>
      {significance.sample_count !== undefined && (
        <p className="text-2xs text-ink-muted">
          {t('flows.promote.sampleCount', { count: significance.sample_count })}
          {significance.minimum_detectable_difference !== undefined &&
            ` · ${t('flows.promote.mdd', {
              value: formatDecimal(significance.minimum_detectable_difference, 4),
            })}`}
          {significance.underpowered && (
            <Badge tone="warn" className="ml-2">
              {t('flows.promote.underpowered')}
            </Badge>
          )}
        </p>
      )}
      {significance.sample_count === undefined && comparison.candidate != null && (
        <p className="text-2xs text-ink-faint">{t('flows.promote.noSignificance')}</p>
      )}
    </div>
  )
}
