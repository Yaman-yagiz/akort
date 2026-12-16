/**
 * Asiri ogrenme (ezberleme) isareti: dogrulama kaybi en iyi degerinden sonra
 * art arda iyilesmiyor, egitim kaybi ise dusmeye devam ediyor.
 *
 * Tek bir yukselis isaret DEGILDIR: hukuk SFT kosusunda 3000. adimda kayip
 * 1,074'ten 1,082'ye cikti, sonra 1,069 ile yeni dibe indi (gurultu). Bu
 * yuzden en az iki ardisik degerlendirme ve belirgin bir fark aranir.
 */

export interface MetricPoint {
  step: number
  value: number
}

export interface OverfitSignal {
  bestStep: number
  bestValue: number
  latestStep: number
  latestValue: number
  /** En iyi degerlendirmeden sonra iyilesmeyen degerlendirme sayisi. */
  evaluationsSinceBest: number
  trainBefore: number
  trainNow: number
}

export const MIN_EVALUATIONS_SINCE_BEST = 2
/** Gurultuyu ayirmak icin en iyiye gore en az %0,5 fark. */
export const MIN_RELATIVE_RISE = 0.005

function finite(points: MetricPoint[]): MetricPoint[] {
  return points
    .filter((point) => Number.isFinite(point.value))
    .sort((left, right) => left.step - right.step)
}

function meanUntil(points: MetricPoint[], end: number, width: number): number | null {
  const window = points.filter((point) => point.step <= end && point.step > end - width)
  if (!window.length) return null
  return window.reduce((sum, point) => sum + point.value, 0) / window.length
}

export function detectOverfit(
  evalLoss: MetricPoint[],
  trainLoss: MetricPoint[],
): OverfitSignal | null {
  const evals = finite(evalLoss)
  if (evals.length < MIN_EVALUATIONS_SINCE_BEST + 1) return null
  let bestIndex = 0
  evals.forEach((point, index) => {
    if (point.value < evals[bestIndex].value) bestIndex = index
  })
  const best = evals[bestIndex]
  const latest = evals[evals.length - 1]
  const since = evals.length - 1 - bestIndex
  if (since < MIN_EVALUATIONS_SINCE_BEST) return null
  if (latest.value < best.value * (1 + MIN_RELATIVE_RISE)) return null

  // Egitim kaybi gurultuludur: iki degerlendirme araligi boyunca ortalama alinir.
  const width = Math.max(1, latest.step - evals[evals.length - 2].step)
  const train = finite(trainLoss)
  const trainBefore = meanUntil(train, best.step, width)
  const trainNow = meanUntil(train, latest.step, width)
  if (trainBefore === null || trainNow === null || trainNow >= trainBefore) return null

  return {
    bestStep: best.step,
    bestValue: best.value,
    latestStep: latest.step,
    latestValue: latest.value,
    evaluationsSinceBest: since,
    trainBefore,
    trainNow,
  }
}
