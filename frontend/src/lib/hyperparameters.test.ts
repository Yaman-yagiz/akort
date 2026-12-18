import { describe, expect, it } from 'vitest'
import { en } from '@/i18n/en'
import { tr } from '@/i18n/tr'
import { HYPERPARAMETER_KEYS, paramDoc } from './hyperparameters'

/**
 * This dictionary is shown to a technical user in the UI. Two things matter:
 * the two languages must not diverge, and the content must really explain
 * something — empty text like "the learning rate is the learning rate" is useless.
 *
 * The texts are in the i18n files (`hyper.*`); key equality is also checked
 * by `i18n.test.ts`.
 */

type Entry = { what: string; effect: string; note?: string }
const EN = en.hyper as Record<string, Entry>
const TR = tr.hyper as Record<string, Entry>

describe('hyperparameter glossary', () => {
  it('is not empty', () => {
    expect(HYPERPARAMETER_KEYS.length).toBeGreaterThan(40)
  })

  it('every entry has both languages', () => {
    for (const key of HYPERPARAMETER_KEYS) {
      expect(EN[key], key).toBeDefined()
      expect(TR[key], key).toBeDefined()
    }
  })

  it('no field is empty', () => {
    for (const key of HYPERPARAMETER_KEYS) {
      for (const [language, bundle] of [
        ['en', EN],
        ['tr', TR],
      ] as const) {
        const doc = bundle[key]!
        expect(doc.what.trim().length, `${key}.${language}.what`).toBeGreaterThan(30)
        expect(doc.effect.trim().length, `${key}.${language}.effect`).toBeGreaterThan(30)
      }
    }
  })

  it('the note field is either present or absent in both languages', () => {
    // Showing a note in only one language means the information is lost when the language changes.
    for (const key of HYPERPARAMETER_KEYS) {
      expect(Boolean(EN[key]!.note), `${key}: note inconsistent`).toBe(Boolean(TR[key]!.note))
    }
  })

  it('the two languages are not copies of each other', () => {
    for (const key of HYPERPARAMETER_KEYS) {
      expect(EN[key]!.what, `${key}: not translated`).not.toBe(TR[key]!.what)
    }
  })

  it('Turkish texts are written with correct spelling (with accented letters)', () => {
    // The old file carried ASCII Turkish ("Ogrenme orani", "icin").
    const ascii = /\b(icin|degil|cok|ogrenme|agirlik|dogrulama|sinif|buyuk|kucuk|yuksek|dusuk)\b/i
    for (const key of HYPERPARAMETER_KEYS) {
      for (const field of ['what', 'effect', 'note'] as const) {
        const text = TR[key]![field]
        if (text) expect(text, `${key}.${field}`).not.toMatch(ascii)
      }
    }
  })

  it('every explanation has a label in the form', () => {
    // A description without a label is not linked to any field; it is orphaned.
    const labels = en.trainingForm.params as Record<string, string>
    for (const key of HYPERPARAMETER_KEYS) {
      expect(labels[key], `${key}: no trainingForm.params label`).toBeDefined()
    }
  })

  it('the language choice returns the correct text', () => {
    const key = HYPERPARAMETER_KEYS[0]!
    expect(paramDoc(key, 'tr')?.what).toBe(TR[key]!.what)
    expect(paramDoc(key, 'tr-TR')?.what).toBe(TR[key]!.what)
    expect(paramDoc(key, 'en')?.what).toBe(EN[key]!.what)
    // An unknown language falls back to English (the default language).
    expect(paramDoc(key, 'de')?.what).toBe(EN[key]!.what)
    // Entries with and without a note come back in the same shape.
    expect(paramDoc('learning_rate', 'en')?.note).toBe(EN.learning_rate!.note)
    expect(paramDoc('max_steps', 'en')?.note).toBeUndefined()
  })

  it('an unknown parameter returns null without blowing up', () => {
    expect(paramDoc('uydurma_parametre', 'en')).toBeNull()
  })

  it('the most used parameters are covered', () => {
    // Common parameters used in 10+ templates must be explained.
    const shared = [
      'learning_rate',
      'per_device_batch_size',
      'gradient_accumulation_steps',
      'num_epochs',
      'lr_scheduler',
      'warmup_ratio',
      'weight_decay',
      'max_grad_norm',
      'gradient_checkpointing',
      'bf16',
      'seed',
      'max_steps',
      'eval_every_n_steps',
      'save_every_n_steps',
      'logging_every_n_steps',
      'deterministic',
    ]
    for (const key of shared) {
      expect(HYPERPARAMETER_KEYS, `${key} not explained`).toContain(key)
    }
  })

  it('quantization and LoRA parameters are covered', () => {
    for (const key of [
      'quantization',
      'bnb_4bit_compute_dtype',
      'bnb_4bit_use_double_quant',
      'optim',
      'lora_r',
      'lora_alpha',
      'lora_dropout',
      'target_modules_preset',
      'modules_to_save',
    ]) {
      expect(HYPERPARAMETER_KEYS, `${key} not explained`).toContain(key)
    }
  })
})
