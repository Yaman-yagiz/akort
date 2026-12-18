/**
 * Metric meaning (UI side): direction, kind and grouping.
 *
 * The primary metric is decided on the SERVER and arrives in API responses as
 * `primary_metric`; it is not guessed here. This file only makes display
 * decisions such as chart grouping and direction arrows. The rules are tested
 * against the SAME cases as `app/services/metric_semantics.py` in the backend,
 * via `docs/contracts/metric_semantics_cases.json`.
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

/** Whether a lower value is better. The measured quantity is the FIRST part of the key. */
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

/** Duration, speed, counter or optimizer state: not a quality measure. */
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
 * Chart groups. When `total_flos` (1e13) and `f1` (0..1) were drawn on the
 * same axis, every quality line looked flat; system counts are a separate group.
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

/** `eval/f1_macro` -> `f1_macro`: short label in tables. */
export function metricLabel(key: string): string {
  return key.replace(/^(eval|test)[/_]/, '')
}
