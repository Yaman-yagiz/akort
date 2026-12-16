import i18n from '@/i18n'
import { formatVram } from '@/lib/format'
import type { EvaluationPrecision } from '@/lib/types'

/**
 * Degerlendirme sonucunun sayfada gosterilen metrikleri ve grafik noktalari.
 */

const RETRIEVAL_KEY = /^(recall|ndcg|hit_rate|precision)@(\d+)$/

/** Getirme metrikleri (`recall@5`, `ndcg@10`...): ada, sonra k'ya gore. */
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
 * Tabloda gosterilmeyen sayilar: orneklem sayisi (metrik degil) ve yargic
 * ortalamasi (guvenilirlik hukmu olmadan gosterilmez; yargic sekmesinde).
 */
const NOT_LISTED = new Set(['support', 'judge_score'])

/** Olculen her sayisal metrik, ada gore. */
export function measuredMetrics(results: Record<string, unknown>): string[] {
  return Object.keys(results)
    .filter(
      (key) =>
        !NOT_LISTED.has(key) && typeof results[key] === 'number' && Number.isFinite(results[key]),
    )
    .sort((a, b) => a.localeCompare(b))
}

/**
 * Guvenilirlik diyagraminin noktalari: yalnizca ornek dusen kutular, tahmine
 * gore sirali. Bos kutular (0, 0) olarak gelir; cizgi onlara geri donup ilmek
 * yapiyor ve modeli oldugundan kotu kalibre gosteriyordu.
 */
export function reliabilityPoints(
  bins: Array<{ count: number; mean_predicted: number; observed_rate: number }>,
): Array<{ predicted: number; observed: number }> {
  return bins
    .filter((bin) => bin.count > 0)
    .map((bin) => ({ predicted: bin.mean_predicted, observed: bin.observed_rate }))
    .sort((a, b) => a.predicted - b.predicted)
}

/** Eski sonuclardaki ASCII Turkce yontem metni: "eval_loss araliginin exp'i". */
const LEGACY_EXP_METHOD = /^(\w+) araliginin exp'i$/
const EXP_METHOD = /^exp\((\w+)\)$/

/**
 * Guven araligi yontemi arayuz dilinde (`bootstrap`, `wilson`,
 * `wilson_boundary`, `exp(eval_loss)`). Taninmayan yontem oldugu gibi.
 */
export function intervalMethodText(method: string | null | undefined): string | null {
  if (!method) return null
  const exp = EXP_METHOD.exec(method) ?? LEGACY_EXP_METHOD.exec(method)
  if (exp) return String(i18n.t('evaluations.intervalMethods.exp', { key: exp[1] }))
  const key = `evaluations.intervalMethods.${method.replace(/[^A-Za-z0-9]+/g, '_')}`
  return i18n.exists(key) ? String(i18n.t(key as never)) : method
}

/** Quantization degerinin arayuz adi (`configValue.quantization.*`); kayitsizsa "kayitsiz". */
export function quantizationLabel(value: string | null | undefined): string {
  if (!value) return String(i18n.t('evaluations.measuredPrecision.unknown'))
  const key = `configValue.quantization.${value}`
  return i18n.exists(key) ? String(i18n.t(key as never)) : value
}

/**
 * LLM olcumunun hangi hassasiyetle yapildigi. Sunum bf16 tabanla yapilir;
 * QLoRA adaptoru 4-bit tabanda olculunce sunulan modelden cok yuksek cikabilir
 * (canli: 1,000 / 0,470). Siniflandirma, ASR ve oturum hedefinde not yoktur.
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
