import { describe, expect, it } from 'vitest'
import { PROBE_COUNT, guardSignal } from './instructionGuard'

const rate = (passed: number) => passed / PROBE_COUNT
const points = (...passed: Array<[number, number]>) =>
  passed.map(([step, value]) => ({ step, value: rate(value) }))

describe('talimat izleme korumasi sinyali', () => {
  it('kapaliyken ya da tek olcumle sinyal yok', () => {
    expect(guardSignal(points([0, 5], [500, 0]), 'off', 2)).toBeNull()
    expect(guardSignal(points([0, 5]), 'measure', 2)).toBeNull()
  })

  it('izin verilen dusus icinde kalirsa sinyal yok', () => {
    expect(guardSignal(points([0, 5], [500, 4], [1000, 3]), 'measure', 2)).toBeNull()
  })

  it('olcum kipinde son olcumu ve tabani verir', () => {
    expect(guardSignal(points([0, 5], [500, 4], [1000, 1], [1500, 0]), 'measure', 2)).toEqual({
      baseline: 5,
      latest: 0,
      latestStep: 1500,
      floor: 3,
      stoppedAt: null,
      restoredStep: null,
    })
  })

  it('durdurma kipinde ilk dusus adimini ve geri yuklenen adimi verir', () => {
    // Even if the baseline point arrives out of order, the first step is the baseline.
    expect(guardSignal(points([1000, 2], [0, 5], [500, 4]), 'stop', 2)).toEqual({
      baseline: 5,
      latest: 2,
      latestStep: 1000,
      floor: 3,
      stoppedAt: 1000,
      restoredStep: 500,
    })
    expect(guardSignal(points([0, 5], [500, 1]), 'stop', 2)?.restoredStep).toBeNull()
  })
})
