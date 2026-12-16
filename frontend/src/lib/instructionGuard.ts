/**
 * Talimat izleme korumasi (training/common/instruction_guard.py): egitim
 * sirasinda her degerlendirme adiminda oturumdaki talimat sinamasinin aynisi.
 * Sonuc `eval/instruction_pass_rate` metrigidir; ilk nokta tabandir (adaptoru
 * kapatilmis taban model).
 */
import type { ChartSeries } from '@/components/charts/MetricChart'

type MetricPoint = ChartSeries['points'][number]

export const GUARD_METRIC = 'eval/instruction_pass_rate'
export const GUARD_FIELD = 'instruction_guard'
export const GUARD_DROP_FIELD = 'instruction_guard_max_drop'
export const GUARD_GUIDE =
  '/app/docs/egitim-parametreleri#talimat-izleme-korumasi-instruction-guard'
/**
 * Setteki sinama sayisi (backend/app/services/instruction_probes.PROBES).
 * `backend/tests/test_instruction_guard.py` bu degerin setle ayni oldugunu denetler.
 */
export const PROBE_COUNT = 12

export interface GuardSignal {
  baseline: number
  latest: number
  latestStep: number
  floor: number
  /** 'stop' kipi tetiklendi: tabanin altindaki ilk olcum. */
  stoppedAt: number | null
  /** Durdurmada geri yuklenen (korumayi gecen son) adim. */
  restoredStep: number | null
}

const count = (rate: number) => Math.round(rate * PROBE_COUNT)

/**
 * Talimat izleme tabanin altina indiyse sinyal; inmediyse ya da olcum yoksa null.
 * Durdurma kipinde tabanin altindaki ilk olcum durdurma adimidir (koruma o
 * adimi kaydetmeden durur).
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
