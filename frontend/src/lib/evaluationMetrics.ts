import i18n from '@/i18n'
import { formatVram } from '@/lib/format'
import type { EvaluationPrecision } from '@/lib/types'

/**
 * Metrics and chart points of an evaluation result shown on the page.
 */

const RETRIEVAL_KEY = /^(recall|ndcg|hit_rate|precision)@(\d+)$/

/** Retrieval metrics (`recall@5`, `ndcg@10`...): by name, then by k. */
export function retrievalKeys(results: Record<string, unknown>): string[] {
  return Object.keys(results)
    .filter((key) => RETRIEVAL_KEY.test(key) && typeof results[key] === 'number')
    .sort((a, b) => {
      const [, nameA = '', kA = '0'] = RETRIEVAL_KEY.exec(a) ?? []
      const [, nameB = '', kB = '0'] = RETRIEVAL_KEY.exec(b) ?? []
      return nameA.localeCompare(nameB) || Number(kA) - Number(kB)
    })
}

export function retrievalLabel(key: string): string {
  const [, name = key, k = ''] = RETRIEVAL_KEY.exec(key) ?? []
  if (name === 'recall') return String(i18n.t('evaluations.recallAt', { k }))
  if (name === 'ndcg') return String(i18n.t('evaluations.ndcg', { k }))
  return key
}

/**
 * Numbers not shown in the table: sample count (not a metric) and judge
 * mean (not shown without a reliability verdict; it is in the judge tab).
 */
const NOT_LISTED = new Set(['support', 'judge_score'])

/** Every measured numeric metric, by name. */
export function measuredMetrics(results: Record<string, unknown>): string[] {
  return Object.keys(results)
    .filter(
      (key) =>
        !NOT_LISTED.has(key) && typeof results[key] === 'number' && Number.isFinite(results[key]),
    )
    .sort((a, b) => a.localeCompare(b))
}

/**
 * Points of the reliability diagram: only buckets that have samples, sorted by
 * prediction. Empty buckets come as (0, 0); the line went back to them, made a
 * loop and showed the model as worse calibrated than it is.
 */
export function reliabilityPoints(
  bins: Array<{ count: number; mean_predicted: number; observed_rate: number }>,
): Array<{ predicted: number; observed: number }> {
  return bins
    .filter((bin) => bin.count > 0)
    .map((bin) => ({ predicted: bin.mean_predicted, observed: bin.observed_rate }))
    .sort((a, b) => a.predicted - b.predicted)
}

/** ASCII Turkish method text in old results: "eval_loss araliginin exp'i". */
const LEGACY_EXP_METHOD = /^(\w+) araliginin exp'i$/
const EXP_METHOD = /^exp\((\w+)\)$/

/**
 * Confidence interval method in the UI language (`bootstrap`, `wilson`,
 * `wilson_boundary`, `exp(eval_loss)`). An unknown method is shown as is.
 */
export function intervalMethodText(method: string | null | undefined): string | null {
  if (!method) return null
  const exp = EXP_METHOD.exec(method) ?? LEGACY_EXP_METHOD.exec(method)
  if (exp) return String(i18n.t('evaluations.intervalMethods.exp', { key: exp[1] }))
  const key = `evaluations.intervalMethods.${method.replace(/[^A-Za-z0-9]+/g, '_')}`
  return i18n.exists(key) ? String(i18n.t(key as never)) : method
}

/** UI name of the quantization value (`configValue.quantization.*`); "not recorded" if missing. */
export function quantizationLabel(value: string | null | undefined): string {
  if (!value) return String(i18n.t('evaluations.measuredPrecision.unknown'))
  const key = `configValue.quantization.${value}`
  return i18n.exists(key) ? String(i18n.t(key as never)) : value
}

/**
 * The precision the LLM measurement was done at. Serving uses a bf16 base;
 * a QLoRA adapter measured on a 4-bit base can score much higher than the served
 * model (live: 1,000 / 0,470). There is no note for classification, ASR or a session target.
 */
export function precisionNote(precision: EvaluationPrecision): string | null {
  if (precision.reason === 'not_applicable' || precision.reason === 'session') return null
  const values = {
    quantization: quantizationLabel(precision.quantization),
    required_mb: formatVram(precision.required_mb),
    capacity_mb: formatVram(precision.capacity_mb),
  }
  const main = String(
    i18n.t(`evaluations.measuredPrecision.${precision.reason}` as never, values as never),
  )
  const trainedQlora = precision.trained_quantization === '4bit-nf4'
  if (trainedQlora && precision.quantization === 'none')
    return `${main} ${String(i18n.t('evaluations.measuredPrecision.trainedQlora'))}`
  return main
}
