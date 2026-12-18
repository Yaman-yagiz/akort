import { readFileSync } from 'node:fs'
import { resolve } from 'node:path'
import { describe, expect, it } from 'vitest'
import { groupMetricKeys, isSystemMetric, lowerIsBetter } from './metrics'

/** The SAME case file as the backend: if the two sides diverge, one of them fails. */
const cases = JSON.parse(
  readFileSync(resolve(__dirname, '../../../docs/contracts/metric_semantics_cases.json'), 'utf-8'),
) as {
  lower_is_better: Record<string, boolean>
  is_system_metric: Record<string, boolean>
}

describe('metrik anlami (backend ile ortak vakalar)', () => {
  it.each(Object.entries(cases.lower_is_better))('yon: %s -> %s', (key, expected) => {
    expect(lowerIsBetter(key)).toBe(expected)
  })

  it.each(Object.entries(cases.is_system_metric))('sistem: %s -> %s', (key, expected) => {
    expect(isSystemMetric(key)).toBe(expected)
  })

  it('kalite ve sistem metriklerini ayri gruplar', () => {
    const groups = groupMetricKeys(['eval/f1_macro', 'train/loss', 'train/total_flos', 'epoch'])
    expect(groups.evaluation).toEqual(['eval/f1_macro'])
    expect(groups.training).toEqual(['train/loss'])
    expect(groups.system).toEqual(['train/total_flos', 'epoch'])
  })
})
