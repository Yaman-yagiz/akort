import type { JsonSchemaProperty } from '@/lib/types'

/** Fields not shown in the form: the page or the server manages them. */
export const HIDDEN_FIELDS = new Set(['retention'])

/**
 * Fields that only make sense for a specific value of another field. `target_modules`
 * is read only with the `custom` preset; it used to be hidden, and choosing `custom`
 * was always rejected from the form (empty list).
 */
export const DEPENDENT_FIELDS: Record<string, { field: string; value: unknown }> = {
  target_modules: { field: 'target_modules_preset', value: 'custom' },
}

/** Should the field be shown in the form with these values (dependent field condition). */
export function fieldApplies(key: string, values: Record<string, unknown>): boolean {
  const dependency = DEPENDENT_FIELDS[key]
  return !dependency || values[dependency.field] === dependency.value
}

/** The field's form type. The training form and the sweep builder use the same rule. */
export function resolveType(property: JsonSchemaProperty): {
  kind: 'number' | 'integer' | 'boolean' | 'string' | 'enum' | 'list'
  options?: string[]
  min?: number
  max?: number
} {
  const variants = property.anyOf ?? [property]
  for (const variant of variants) {
    if (variant.const) continue
    if (variant.enum) return { kind: 'enum', options: variant.enum }
    const type = Array.isArray(variant.type) ? variant.type[0] : variant.type
    if (type === 'boolean') return { kind: 'boolean' }
    // Text list (`sample_prompts`, `target_modules`): one value per line.
    if (type === 'array') return { kind: 'list', max: variant.maxItems }
    if (type === 'integer' || type === 'number') {
      return {
        kind: type === 'integer' ? 'integer' : 'number',
        min: variant.minimum ?? variant.exclusiveMinimum,
        max: variant.maximum,
      }
    }
  }
  const constants = variants.filter((variant) => variant.const).map((variant) => variant.const!)
  if (constants.length > 1) return { kind: 'enum', options: constants }
  return { kind: 'string' }
}
