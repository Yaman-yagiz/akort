/**
 * Overfitting (memorisation) signal: the validation loss has not improved for
 * several evaluations in a row after its best value, while the training loss
 * keeps falling.
 *
 * A single rise is NOT a signal: in the legal (hukuk) SFT run the loss went
 * from 1.074 to 1.082 at step 3000, then dropped to a new low of 1.069
 * (noise). So at least two consecutive evaluations and a clear gap are required.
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
  /** Number of evaluations without improvement after the best evaluation. */
  evaluationsSinceBest: number
  trainBefore: number
  trainNow: number
}

export const MIN_EVALUATIONS_SINCE_BEST = 2
/** At least a 0.5% gap from the best, to tell it apart from noise. */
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

  // Training loss is noisy: it is averaged over two evaluation intervals.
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
