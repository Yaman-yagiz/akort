/**
 * Metrik anlami (arayuz tarafi): yon, tur ve gruplama.
 *
 * Birincil metrik SUNUCUDA belirlenir ve API yanitlarinda `primary_metric`
 * olarak gelir; burada tahmin edilmez. Bu dosya yalnizca grafik gruplama ve
 * yon oklari gibi gosterim kararlarini verir. Kurallar
 * `docs/contracts/metric_semantics_cases.json` ile backend'deki
 * `app/services/metric_semantics.py` ile AYNI vakalarla test edilir.
 */

export interface PrimaryMetric {
  key: string
  value: number
  lower_is_better: boolean
}

const PREFIXES = ['eval/', 'train/', 'test/', 'eval_', 'train_', 'test_']

const LOWER_FIRST = new Set([
  'loss',
  'logloss',
  'nll',
  'perplexity',
  'ppl',
  'wer',
  'cer',
  'brier',
  'fpr',
  'ece',
  'mae',
  'mse',
  'rmse',
  'error',
  'latency',
  'rtf',
])

const SYSTEM_KEYS = new Set([
  'epoch',
  'step',
  'global_step',
  'runtime',
  'total_flos',
  'flos',
  'learning_rate',
  'lr',
  'grad_norm',
  'sample_count',
  'evaluated_queries',
  'estimators_used',
  'train_runtime',
  'num_tokens',
  'memory',
  'gpu_memory',
])

export function stripPrefix(key: string): string {
  const lowered = key.trim().toLowerCase()
  for (const prefix of PREFIXES) {
    if (lowered.startsWith(prefix)) return lowered.slice(prefix.length)
  }
  return lowered
}

function tokens(key: string): string[] {
  return stripPrefix(key)
    .split(/[/_@.-]+/)
    .filter(Boolean)
}

/** Dusuk deger mi daha iyi. Olculen nicelik anahtarin ILK parcasidir. */
export function lowerIsBetter(key: string): boolean {
  const parts = tokens(key)
  if (parts.length === 0) return false
  return (
    LOWER_FIRST.has(parts[0]) ||
    parts.includes('loss') ||
    parts.includes('logloss') ||
    parts.includes('error')
  )
}

/** Sure, hiz, sayac ya da iyilestirici durumu: kalite olcusu degil. */
export function isSystemMetric(key: string): boolean {
  const bare = stripPrefix(key)
  if (SYSTEM_KEYS.has(bare)) return true
  return (
    bare.endsWith('_per_second') ||
    bare.endsWith('runtime') ||
    bare.endsWith('_flos') ||
    bare.startsWith('train_')
  )
}

export type MetricGroup = 'evaluation' | 'training' | 'system'

/**
 * Grafik gruplari. `total_flos` (1e13) ile `f1` (0..1) ayni eksende
 * cizilince tum kalite cizgileri duz gorunuyordu; sistem sayilari ayri grup.
 */
export function metricGroup(key: string): MetricGroup {
  if (isSystemMetric(key)) return 'system'
  const lowered = key.toLowerCase()
  if (lowered.startsWith('train/') || lowered.startsWith('train_')) return 'training'
  return 'evaluation'
}

export function groupMetricKeys(keys: string[]): Record<MetricGroup, string[]> {
  const groups: Record<MetricGroup, string[]> = { evaluation: [], training: [], system: [] }
  for (const key of keys) groups[metricGroup(key)].push(key)
  return groups
}

/** `eval/f1_macro` -> `f1_macro`: tablolarda kisa etiket. */
export function metricLabel(key: string): string {
  return key.replace(/^(eval|test)[/_]/, '')
}
