import { describe, expect, it } from 'vitest'
import { detectOverfit, type MetricPoint } from './overfit'
import { headingIds } from './docs'
import parametreler from '@/content/kilavuz/04-egitim-parametreleri.md?raw'
import { OVERFIT_GUIDE_PATH } from '@/components/domain/OverfitAlert'

/** Her 10 adimda bir egitim kaybi: `from`dan `to`ya dogrusal. */
function trainLine(fromStep: number, toStep: number, from: number, to: number): MetricPoint[] {
  const points: MetricPoint[] = []
  for (let step = fromStep; step <= toStep; step += 10) {
    const share = (step - fromStep) / Math.max(1, toStep - fromStep)
    points.push({ step, value: from + (to - from) * share })
  }
  return points
}

// Canli hukuk SFT kosusu (4.179 adim): tek bir yukselis (3000) ve yeni dip.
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

describe('asiri ogrenme isareti', () => {
  it('gercek hukuk kosusunda uyarmaz: 3000. adimdaki tek yukselis gurultuydu', () => {
    expect(detectOverfit(HUKUK_EVAL, HUKUK_TRAIN)).toBeNull()
    // Kosu 3000. adimdayken de uyarmaz: en iyiden sonra yalnizca BIR degerlendirme.
    expect(detectOverfit(HUKUK_EVAL.slice(0, 6), HUKUK_TRAIN)).toBeNull()
  })

  it('dogrulama art arda kotulesir, egitim kaybi duserse uyarir', () => {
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

  it('egitim kaybi da yukseliyorsa bu ezberleme degil (or. kararsizlik): uyarmaz', () => {
    const evals = [
      { step: 100, value: 2.0 },
      { step: 200, value: 2.1 },
      { step: 300, value: 2.3 },
    ]
    expect(detectOverfit(evals, trainLine(10, 300, 1.8, 2.4))).toBeNull()
  })

  it('kucuk farklar ve sonlu olmayan degerler isaret uretmez', () => {
    const evals = [
      { step: 100, value: 1.0 },
      { step: 200, value: 1.001 },
      { step: 300, value: 1.002 },
      { step: 400, value: Number.NaN },
    ]
    expect(detectOverfit(evals, trainLine(10, 300, 1.2, 0.8))).toBeNull()
    expect(detectOverfit([], [])).toBeNull()
  })

  it('kilavuz baglantisi var olan bir basliga gider', () => {
    const anchor = OVERFIT_GUIDE_PATH.split('#')[1]
    expect(headingIds(parametreler).map((heading) => heading.id)).toContain(anchor)
  })
})
