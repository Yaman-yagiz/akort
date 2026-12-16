/**
 * Hiperparametre aciklamalari.
 *
 * Hedef kitle: makine ogrenmesi altyapisi OLAN bir kullanici. "Ogrenme orani
 * modelin ne kadar hizli ogrendigini belirler" gibi cumleler yazilmaz;
 * bunun yerine degerin neyi KONTROL ettigi, degistiginde NE olacagi ve varsa
 * diger parametrelerle ETKILESIMI yazilir.
 *
 * Metinler i18n dosyalarindadir (`hyper.<parametre>.{what,effect,note}`):
 * eskiden burada sabit duruyordu ve Turkce metinler ASCII yazimdaydi; dil
 * dosyasina tasininca iki dilin anahtar esitligi `i18n.test.ts` ile, dogru
 * Turkce yazim da `tr.ts`'in geri kalaniyla ayni kuralla korunur. Etiketler
 * (`trainingForm.params.*`) ayri durur; burada yalnizca yardim metni vardir.
 */
import i18n from '@/i18n'
import { en } from '@/i18n/en'

export interface ParamDoc {
  /** Degerin teknik olarak neyi kontrol ettigi. */
  what: string
  /** Buyutunce / kucultunce ne olur. */
  effect: string
  /** Tuzak, etkilesim veya 8 GB'a ozel not. */
  note?: string
}

/** Aciklamasi olan parametreler (Ingilizce varsayilan dil dosyasindan). */
export const HYPERPARAMETER_KEYS: readonly string[] = Object.keys(en.hyper)

const DOCUMENTED = new Set(HYPERPARAMETER_KEYS)

/** Arayuz diline gore aciklama; bilinmeyen dil Ingilizce'ye duser. */
export function paramDoc(key: string, language: string): ParamDoc | null {
  if (!DOCUMENTED.has(key)) return null
  const lng = language.toLowerCase().startsWith('tr') ? 'tr' : 'en'
  const entry = i18n.getResource(lng, 'translation', `hyper.${key}`) as ParamDoc | undefined
  if (!entry?.what || !entry.effect) return null
  return entry.note
    ? { what: entry.what, effect: entry.effect, note: entry.note }
    : { what: entry.what, effect: entry.effect }
}
