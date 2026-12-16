import { describe, expect, it } from 'vitest'
import { en } from '@/i18n/en'
import { tr } from '@/i18n/tr'
import { HYPERPARAMETER_KEYS, paramDoc } from './hyperparameters'

/**
 * Bu sozluk arayuzde teknik bir kullaniciya gosterilir. Iki sey onemli:
 * iki dilin ayrismamasi ve icerigin gercekten aciklayici olmasi —
 * "ogrenme orani ogrenme oranidir" turu bos metin ise yaramaz.
 *
 * Metinler i18n dosyalarindadir (`hyper.*`); anahtar esitligi ayrica
 * `i18n.test.ts` ile de denetlenir.
 */

type Entry = { what: string; effect: string; note?: string }
const EN = en.hyper as Record<string, Entry>
const TR = tr.hyper as Record<string, Entry>

describe('hiperparametre sozlugu', () => {
  it('bos degil', () => {
    expect(HYPERPARAMETER_KEYS.length).toBeGreaterThan(40)
  })

  it('her giriste iki dil de var', () => {
    for (const key of HYPERPARAMETER_KEYS) {
      expect(EN[key], key).toBeDefined()
      expect(TR[key], key).toBeDefined()
    }
  })

  it('hicbir alan bos degil', () => {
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

  it('not alani iki dilde de ya var ya yok', () => {
    // Tek dilde not gostermek, dil degistirince bilginin kaybolmasi demek.
    for (const key of HYPERPARAMETER_KEYS) {
      expect(Boolean(EN[key]!.note), `${key}: not tutarsiz`).toBe(Boolean(TR[key]!.note))
    }
  })

  it('iki dil birbirinin kopyasi degil', () => {
    for (const key of HYPERPARAMETER_KEYS) {
      expect(EN[key]!.what, `${key}: ceviri yapilmamis`).not.toBe(TR[key]!.what)
    }
  })

  it('Turkce metinler dogru yazimla (aksanli harflerle) yazilmis', () => {
    // Eski dosya ASCII Turkce tasiyordu ("Ogrenme orani", "icin").
    const ascii = /\b(icin|degil|cok|ogrenme|agirlik|dogrulama|sinif|buyuk|kucuk|yuksek|dusuk)\b/i
    for (const key of HYPERPARAMETER_KEYS) {
      for (const field of ['what', 'effect', 'note'] as const) {
        const text = TR[key]![field]
        if (text) expect(text, `${key}.${field}`).not.toMatch(ascii)
      }
    }
  })

  it('her aciklamanin formda bir etiketi var', () => {
    // Etiketi olmayan bir aciklama hicbir alana baglanmaz; yetim kalir.
    const labels = en.trainingForm.params as Record<string, string>
    for (const key of HYPERPARAMETER_KEYS) {
      expect(labels[key], `${key}: trainingForm.params etiketi yok`).toBeDefined()
    }
  })

  it('dil secimi dogru metni dondurur', () => {
    const key = HYPERPARAMETER_KEYS[0]!
    expect(paramDoc(key, 'tr')?.what).toBe(TR[key]!.what)
    expect(paramDoc(key, 'tr-TR')?.what).toBe(TR[key]!.what)
    expect(paramDoc(key, 'en')?.what).toBe(EN[key]!.what)
    // Bilinmeyen dil Ingilizce'ye duser (varsayilan dil).
    expect(paramDoc(key, 'de')?.what).toBe(EN[key]!.what)
    // Notu olan ve olmayan girisler ayni bicimde doner.
    expect(paramDoc('learning_rate', 'en')?.note).toBe(EN.learning_rate!.note)
    expect(paramDoc('max_steps', 'en')?.note).toBeUndefined()
  })

  it('bilinmeyen parametre null doner, patlamaz', () => {
    expect(paramDoc('uydurma_parametre', 'en')).toBeNull()
  })

  it('en sik kullanilan parametreler kapsanmis', () => {
    // 10+ sablonda gecen ortak parametreler mutlaka aciklanmali.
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
      expect(HYPERPARAMETER_KEYS, `${key} aciklanmamis`).toContain(key)
    }
  })

  it('quantization ve LoRA parametreleri kapsanmis', () => {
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
      expect(HYPERPARAMETER_KEYS, `${key} aciklanmamis`).toContain(key)
    }
  })
})
