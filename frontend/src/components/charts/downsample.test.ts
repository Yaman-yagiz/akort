import { describe, expect, it } from 'vitest'
import { appendBounded, downsampleMinMax } from './downsample'
import { limitSeries, mergeSeries } from './MetricChart'

const series = (count: number) =>
  Array.from({ length: count }, (_, step) => ({ step, value: Math.sin(step / 40) }))

describe('downsampleMinMax', () => {
  it('kisa seriyi oldugu gibi dondurur', () => {
    const points = series(10)
    expect(downsampleMinMax(points, 100, (p) => p.value)).toEqual(points)
  })

  it('siniri asmaz; ilk ve son nokta her zaman dahil', () => {
    const points = series(20_000)
    const kept = downsampleMinMax(points, 300, (p) => p.value)
    expect(kept.length).toBeLessThanOrEqual(300)
    expect(kept[0]).toBe(points[0])
    expect(kept[kept.length - 1]).toBe(points[points.length - 1])
  })

  it('tek adimlik tepe ve dip kaybolmaz', () => {
    const points = series(20_000)
    points[4_321] = { step: 4_321, value: 99 }
    points[15_000] = { step: 15_000, value: -99 }
    const kept = downsampleMinMax(points, 100, (p) => p.value)
    expect(kept).toContainEqual({ step: 4_321, value: 99 })
    expect(kept).toContainEqual({ step: 15_000, value: -99 })
  })

  it('adim sirasi korunur ve nokta tekrarlanmaz', () => {
    const kept = downsampleMinMax(series(5_000), 64, (p) => p.value)
    const steps = kept.map((p) => p.step)
    expect(steps).toEqual([...steps].sort((a, b) => a - b))
    expect(new Set(steps).size).toBe(steps.length)
  })
})

describe('appendBounded (canli akis)', () => {
  it('sinir asilinca yariya seyreltir; son nokta ve tepe korunur', () => {
    let buffer: Array<{ step: number; value: number }> = []
    for (let step = 0; step < 10_000; step += 1) {
      const value = step === 777 ? 50 : Math.cos(step / 30)
      buffer = appendBounded(buffer, [{ step, value }], 1000, (p) => p.value)
      expect(buffer.length).toBeLessThanOrEqual(1000)
    }
    expect(buffer[buffer.length - 1]!.step).toBe(9_999)
    expect(buffer).toContainEqual({ step: 777, value: 50 })
  })
})

describe('MetricChart yardimcilari', () => {
  it('limitSeries uzun seriyi kirpar, kisa seriye dokunmaz', () => {
    const short = { key: 'eval/f1', label: 'f1', points: series(3) }
    const long = { key: 'train/loss', label: 'loss', points: series(50_000) }
    const [a, b] = limitSeries([short, long], 500)
    expect(a).toBe(short)
    expect(b!.points.length).toBeLessThanOrEqual(500)
  })

  it('mergeSeries farkli adim izgaralarini sirali birlestirir', () => {
    const rows = mergeSeries([
      {
        key: 'train',
        label: 'train',
        points: [0, 10, 20, 30].map((step) => ({ step, value: step })),
      },
      { key: 'eval', label: 'eval', points: [5, 25].map((step) => ({ step, value: -step })) },
    ])
    expect(rows.map((row) => row.step)).toEqual([0, 5, 10, 20, 25, 30])
    expect(rows.find((row) => row.step === 25)).toEqual({ step: 25, eval: -25 })
  })

  it('ayni adimdaki ikinci deger ilk olcumun yerine gecmez', () => {
    // Old runners wrote the best checkpoint's measurement as a second point on the
    // last step; the chart showed 0.7531 instead of 0.7896 at step 6.
    const rows = mergeSeries([
      {
        key: 'eval/pr_auc',
        label: 'pr_auc',
        points: [
          { step: 3, value: 0.7531 },
          { step: 6, value: 0.7896 },
          { step: 6, value: 0.7531 },
        ],
      },
    ])
    expect(rows).toEqual([
      { step: 3, 'eval/pr_auc': 0.7531 },
      { step: 6, 'eval/pr_auc': 0.7896 },
    ])
  })
})
