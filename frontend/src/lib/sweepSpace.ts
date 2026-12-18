import { HIDDEN_FIELDS, resolveType } from '@/lib/configSchema'
import type { JsonSchema } from '@/lib/types'

/**
 * Building the sweep search space row by row.
 *
 * The user does not have to write JSON: each row is a field and the values to
 * try for it. A list or (for numeric fields) a range is given; the rows are
 * turned into the `search_space` object the server expects
 * (`{"learning_rate": [1e-5, 5e-5], "lora_r": {"min": 8, "max": 32, "count": 3}}`).
 */

export type SweepFieldKind = 'number' | 'integer' | 'boolean' | 'enum'

export interface SweepField {
  key: string
  kind: SweepFieldKind
  options?: string[]
  min?: number
  max?: number
  default?: unknown
}

export interface SweepRow {
  id: string
  field: string
  mode: 'list' | 'range'
  /** Numeric list: "2e-5, 5e-5, 1e-4". */
  list: string
  /** Selected values in a choice or boolean field ("true"/"false"). */
  choices: string[]
  min: string
  max: string
  count: string
  /** Whether the range is logarithmic (fields swept by order of magnitude, like learning rate). */
  log: boolean
}

export type SweepRowError =
  | 'field'
  | 'duplicate_field'
  | 'empty'
  | 'number'
  | 'integer'
  | 'duplicate_value'
  | 'range_order'
  | 'range_count'
  | 'range_log'

/**
 * Commonly swept hyperparameters come first: "Alan ekle" (Add field) suggests
 * the next field in this order, and they also sit at the top of the picker.
 * The rest keep the schema order.
 */
const PREFERRED = [
  'learning_rate',
  'lora_r',
  'lora_alpha',
  'lora_dropout',
  'per_device_batch_size',
  'num_epochs',
  'weight_decay',
  'warmup_ratio',
  'beta',
  'n_estimators',
  'num_leaves',
  'max_depth',
  'class_weighting',
  'label_smoothing',
]

function preference(key: string): number {
  const index = PREFERRED.indexOf(key)
  return index === -1 ? PREFERRED.length : index
}

/** Non-numeric or nested (list/object) fields are not swept. */
export function sweepableFields(schema: JsonSchema, excluded: Iterable<string> = []): SweepField[] {
  const skip = new Set([...HIDDEN_FIELDS, ...excluded])
  const fields: SweepField[] = []
  for (const [key, property] of Object.entries(schema.properties ?? {})) {
    if (skip.has(key)) continue
    const type = resolveType(property)
    if (type.kind === 'string' || type.kind === 'list') continue
    fields.push({
      key,
      kind: type.kind,
      options: type.options,
      min: type.min,
      max: type.max,
      default: property.default,
    })
  }
  // Array.prototype.sort is stable: the schema order is kept for equal priorities.
  return fields.sort((a, b) => preference(a.key) - preference(b.key))
}

let rowSequence = 0

export function newRow(field: SweepField | undefined): SweepRow {
  rowSequence += 1
  const base: SweepRow = {
    id: `row-${rowSequence}`,
    field: field?.key ?? '',
    mode: 'list',
    list: '',
    choices: [],
    min: '',
    max: '',
    count: '3',
    log: false,
  }
  if (!field) return base
  if (field.kind === 'enum') return { ...base, choices: [...(field.options ?? [])].slice(0, 2) }
  if (field.kind === 'boolean') return { ...base, choices: ['true', 'false'] }
  const value = typeof field.default === 'number' ? field.default : null
  if (value === null || value === 0) return base
  if (field.kind === 'integer') {
    const values = [...new Set([Math.max(1, Math.round(value / 2)), value, value * 2])]
    return { ...base, list: values.join(', ') }
  }
  // Small values such as the learning rate: half, itself, double.
  return { ...base, list: [value / 2, value, value * 2].map(compactNumber).join(', ') }
}

function compactNumber(value: number): string {
  return Number(value.toPrecision(3)).toString()
}

/** Rows suggested on open, based on the template: the learning rate, if present. */
export function initialRows(fields: SweepField[]): SweepRow[] {
  const preferred = fields.find((field) => field.key === 'learning_rate') ?? fields[0]
  return preferred ? [newRow(preferred)] : []
}

const SEPARATOR = /[\s,;]+/

function parseNumbers(text: string, integer: boolean): number[] | SweepRowError {
  const parts = text.split(SEPARATOR).filter(Boolean)
  if (parts.length === 0) return 'empty'
  const values: number[] = []
  for (const part of parts) {
    const value = Number(part)
    if (!Number.isFinite(value)) return 'number'
    if (integer && !Number.isInteger(value)) return 'integer'
    values.push(value)
  }
  return values
}

function parseChoice(field: SweepField, choice: string): unknown {
  if (field.kind === 'boolean') return choice === 'true'
  return choice
}

/** The value of a row to send to the server, or its error. */
export function rowValue(
  row: SweepRow,
  field: SweepField | undefined,
): { value: unknown } | { error: SweepRowError } {
  if (!field) return { error: 'field' }
  if (field.kind === 'enum' || field.kind === 'boolean') {
    if (row.choices.length === 0) return { error: 'empty' }
    return { value: row.choices.map((choice) => parseChoice(field, choice)) }
  }
  const integer = field.kind === 'integer'
  if (row.mode === 'list') {
    const values = parseNumbers(row.list, integer)
    if (typeof values === 'string') return { error: values }
    if (new Set(values).size !== values.length) return { error: 'duplicate_value' }
    return { value: values }
  }
  const bounds = parseNumbers(`${row.min} ${row.max}`, integer)
  if (typeof bounds === 'string') return { error: bounds }
  if (bounds.length !== 2) return { error: 'empty' }
  const [min, max] = bounds as [number, number]
  if (!(min < max)) return { error: 'range_order' }
  const count = Number(row.count)
  if (!Number.isInteger(count) || count < 2 || count > 10) return { error: 'range_count' }
  if (row.log && min <= 0) return { error: 'range_log' }
  return { value: { min, max, count, ...(row.log ? { scale: 'log' } : {}) } }
}

export interface BuiltSpace {
  space: Record<string, unknown>
  errors: Record<string, SweepRowError>
}

export function buildSearchSpace(rows: SweepRow[], fields: SweepField[]): BuiltSpace {
  const byKey = new Map(fields.map((field) => [field.key, field]))
  const space: Record<string, unknown> = {}
  const errors: Record<string, SweepRowError> = {}
  for (const row of rows) {
    if (row.field && row.field in space) {
      errors[row.id] = 'duplicate_field'
      continue
    }
    const result = rowValue(row, byKey.get(row.field))
    if ('error' in result) errors[row.id] = result.error
    else space[row.field] = result.value
  }
  return { space, errors }
}
