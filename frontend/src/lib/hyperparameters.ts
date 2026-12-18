/**
 * Hyperparameter descriptions.
 *
 * Audience: a user WITH a machine learning background. Sentences like "the
 * learning rate sets how fast the model learns" are not written; instead
 * we write what the value CONTROLS, WHAT happens when it changes and, if any,
 * its INTERACTION with other parameters.
 *
 * The texts are in the i18n files (`hyper.<parameter>.{what,effect,note}`):
 * they used to be fixed here, with the Turkish texts written in ASCII; after
 * moving to the language files, key equality of the two languages is guarded by
 * `i18n.test.ts`, and correct Turkish spelling by the same rule as the rest of
 * `tr.ts`. Labels (`trainingForm.params.*`) live separately; only help text is here.
 */
import i18n from '@/i18n'
import { en } from '@/i18n/en'

export interface ParamDoc {
  /** What the value technically controls. */
  what: string
  /** What happens when it is increased / decreased. */
  effect: string
  /** Pitfall, interaction or an 8 GB-specific note. */
  note?: string
}

/** Parameters that have a description (from the English default language file). */
export const HYPERPARAMETER_KEYS: readonly string[] = Object.keys(en.hyper)

const DOCUMENTED = new Set(HYPERPARAMETER_KEYS)

/** Description in the UI language; an unknown language falls back to English. */
export function paramDoc(key: string, language: string): ParamDoc | null {
  if (!DOCUMENTED.has(key)) return null
  const lng = language.toLowerCase().startsWith('tr') ? 'tr' : 'en'
  const entry = i18n.getResource(lng, 'translation', `hyper.${key}`) as ParamDoc | undefined
  if (!entry?.what || !entry.effect) return null
  return entry.note
    ? { what: entry.what, effect: entry.effect, note: entry.note }
    : { what: entry.what, effect: entry.effect }
}
