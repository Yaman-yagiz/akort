import { describe, expect, it } from 'vitest'
import { detectOverfit, type MetricPoint } from './overfit'
import { headingIds } from './docs'
import parametreler from '@/content/kilavuz/04-egitim-parametreleri.md?raw'
import { OVERFIT_GUIDE_PATH } from '@/components/domain/OverfitAlert'

/** Training loss every 10 steps: linear from `from` to `to`. */
function trainLine(fromStep: number, toStep: number, from: number, to: number): MetricPoint[] {
  const points: MetricPoint[] = []
  for (let step = fromStep; step <= toStep; step += 10) {
    const share = (step - fromStep) / Math.max(1, toStep - fromStep)
    points.push({ step, value: from + (to - from) * share })
  }
  return points
}

// Live legal (hukuk) SFT run (4,179 steps): a single rise (3000) and a new low.
const HUKUK_EVAL: MetricPoint[] = [
  { step: 500, value: 1.3919 },
  { step: 1000, value: 1.2629 },
  { step: 1500, value: 1.1904 },
  { step: 2000, value: 1.1341 },
  { step: 2500, value: 1.0744 },
  { step: 3000, value: 1.082 },
  { step: 3500, value: 1.0694 },
  { step: 4000, value: 1.0668 },
  { step: 4179, value: 1.0666 },
]
const HUKUK_TRAIN = trainLine(10, 4179, 1.45, 0.59)

describe('overfitting signal', () => {
  it('does not warn on the real law run: the single rise at step 3000 was noise', () => {
    expect(detectOverfit(HUKUK_EVAL, HUKUK_TRAIN)).toBeNull()
    // No warning at step 3000 either: only ONE evaluation after the best.
    expect(detectOverfit(HUKUK_EVAL.slice(0, 6), HUKUK_TRAIN)).toBeNull()
  })

  it('warns when validation gets worse in a row while the training loss falls', () => {
    const evals = [
      ...HUKUK_EVAL.slice(0, 5),
      { step: 3000, value: 1.09 },
      { step: 3500, value: 1.12 },
    ]
    const signal = detectOverfit(evals, trainLine(10, 3500, 1.45, 0.62))
    expect(signal).not.toBeNull()
    expect(signal?.bestStep).toBe(2500)
    expect(signal?.evaluationsSinceBest).toBe(2)
    expect(signal?.latestValue).toBe(1.12)
    expect(signal!.trainNow).toBeLessThan(signal!.trainBefore)
  })

  it('if the training loss is rising too this is not memorization (e.g. instability): no warning', () => {
    const evals = [
      { step: 100, value: 2.0 },
      { step: 200, value: 2.1 },
      { step: 300, value: 2.3 },
    ]
    expect(detectOverfit(evals, trainLine(10, 300, 1.8, 2.4))).toBeNull()
  })

  it('small differences and non-finite values produce no signal', () => {
    const evals = [
      { step: 100, value: 1.0 },
      { step: 200, value: 1.001 },
      { step: 300, value: 1.002 },
      { step: 400, value: Number.NaN },
    ]
    expect(detectOverfit(evals, trainLine(10, 300, 1.2, 0.8))).toBeNull()
    expect(detectOverfit([], [])).toBeNull()
  })

  it('the guide link goes to an existing heading', () => {
    const anchor = OVERFIT_GUIDE_PATH.split('#')[1]
    expect(headingIds(parametreler).map((heading) => heading.id)).toContain(anchor)
  })
})
