import type { JsonSchemaProperty } from '@/lib/types'

/** Formda gosterilmeyen alanlar: sayfa ya da sunucu yonetir. */
export const HIDDEN_FIELDS = new Set(['retention'])

/**
 * Yalnizca baska bir alanin belirli degerinde anlamli alanlar. `target_modules`
 * yalnizca `custom` preset'te okunur; eskiden gizliydi ve `custom` secimi
 * formdan hep reddediliyordu (bos liste).
 */
export const DEPENDENT_FIELDS: Record<string, { field: string; value: unknown }> = {
  target_modules: { field: 'target_modules_preset', value: 'custom' },
}

/** Alan bu degerlerle formda gosterilmeli mi (bagimli alan kosulu). */
export function fieldApplies(key: string, values: Record<string, unknown>): boolean {
  const dependency = DEPENDENT_FIELDS[key]
  return !dependency || values[dependency.field] === dependency.value
}

/** Alanin form turu. Egitim formu ve tarama olusturucusu ayni kurali kullanir. */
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
    // Metin listesi (`sample_prompts`, `target_modules`): satir basina bir deger.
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
