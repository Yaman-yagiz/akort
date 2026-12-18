/**
 * Plan for the run charts: which series goes to which chart (BUG-ui-10).
 *
 * Separate from the component file: the pure functions are tested, and fast
 * refresh only works in files that export components.
 */
import type { ChartSeries } from '@/components/charts/MetricChart'
import type { MetricGroup } from '@/lib/metrics'
import { isLossKey, splitRunSeries } from './lifecycle'

/** All points within 0..1: a ratio metric (f1, accuracy, precision...). */
export function isUnitIntervalSeries(series: ChartSeries): boolean {
  return (
    series.points.length > 0 && series.points.every((point) => point.value >= 0 && point.value <= 1)
  )
}

export interface RunChartPlan {
  primary: ChartSeries | null
  /** If the primary metric is in the loss family, the loss series join its chart. */
  primaryWithLoss: boolean
  loss: ChartSeries[]
  /** List of charts per group; each chart carries series on the same scale. */
  charts: Record<MetricGroup, ChartSeries[][]>
}

/**
 * Rule: one axis, but metrics with different scales are not put on the same chart.
 * - The primary metric (chosen on the server) in its own chart.
 * - The loss family (train/loss, eval/loss) in one chart.
 * - Evaluation metrics in the 0..1 range in one chart; those outside the
 *   range (like perplexity) each in their own small chart.
 * - System/counter metrics (`isSystemMetric`: total_flos, runtime,
 *   *_per_second, epoch, learning_rate, grad_norm) each in their own small
 *   chart; none is drawn on the same axis as the quality series. Previously
 *   `train/total_flos` (~1e15) shared the axis with the others: labels were
 *   cut off and the quality lines stuck to zero.
 */
export function planRunCharts(
  series: ChartSeries[],
  primaryKey: string | null | undefined,
): RunChartPlan {
  const split = splitRunSeries(series, primaryKey)
  const bounded = split.groups.evaluation.filter(isUnitIntervalSeries)
  const unbounded = split.groups.evaluation.filter((item) => !isUnitIntervalSeries(item))
  return {
    primary: split.primary,
    primaryWithLoss: Boolean(split.primary && isLossKey(split.primary.key)),
    loss: split.loss,
    charts: {
      evaluation: [...(bounded.length > 0 ? [bounded] : []), ...unbounded.map((item) => [item])],
      training: split.groups.training.map((item) => [item]),
      system: split.groups.system.map((item) => [item]),
    },
  }
}
