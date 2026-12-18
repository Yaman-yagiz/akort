/**
 * Instruction-following guard (training/common/instruction_guard.py): the same
 * instruction probe as in the session, at every evaluation step during training.
 * The result is the `eval/instruction_pass_rate` metric; the first point is the
 * baseline (the base model with the adapter disabled).
 */
import type { ChartSeries } from '@/components/charts/MetricChart'

type MetricPoint = ChartSeries['points'][number]

export const GUARD_METRIC = 'eval/instruction_pass_rate'
export const GUARD_FIELD = 'instruction_guard'
export const GUARD_DROP_FIELD = 'instruction_guard_max_drop'
export const GUARD_GUIDE =
  '/app/docs/egitim-parametreleri#talimat-izleme-korumasi-instruction-guard'
/**
 * Number of probes in the set (backend/app/services/instruction_probes.PROBES).
 * `backend/tests/test_instruction_guard.py` checks that this value matches the set.
 */
export const PROBE_COUNT = 12

export interface GuardSignal {
  baseline: number
  latest: number
  latestStep: number
  floor: number
  /** The 'stop' mode triggered: the first measurement below the baseline. */
  stoppedAt: number | null
  /** The step restored on stop (the last one that passed the guard). */
  restoredStep: number | null
}

const count = (rate: number) => Math.round(rate * PROBE_COUNT)

/**
 * A signal if instruction following dropped below the baseline; null if it did not
 * or there is no measurement. In stop mode the first measurement below the baseline
 * is the stop step (the guard stops without saving that step).
 */
export function guardSignal(
  points: MetricPoint[],
  mode: string | undefined,
  maxDrop: number,
): GuardSignal | null {
  if (!mode || mode === 'off' || points.length < 2) return null
  const sorted = [...points].sort((a, b) => a.step - b.step)
  const baseline = count(sorted[0].value)
  const floor = baseline - maxDrop
  const measured = sorted.slice(1)
  const firstBelow = measured.find((point) => count(point.value) < floor)
  if (!firstBelow) return null
  const latest = measured[measured.length - 1]
  const stopped = mode === 'stop'
  const lastGood = measured.filter(
    (point) => point.step < firstBelow.step && count(point.value) >= floor,
  )
  return {
    baseline,
    latest: count(stopped ? firstBelow.value : latest.value),
    latestStep: stopped ? firstBelow.step : latest.step,
    floor,
    stoppedAt: stopped ? firstBelow.step : null,
    restoredStep: stopped && lastGood.length ? lastGood[lastGood.length - 1].step : null,
  }
}
