import i18n from 'i18next'
import { initReactI18next } from 'react-i18next'
import { setFormatLocale } from '@/lib/format'
import { en } from './en'

export const SUPPORTED_LANGUAGES = [
  { code: 'en', label: 'English', htmlLang: 'en' },
  { code: 'tr', label: 'Türkçe', htmlLang: 'tr' },
] as const

export type LanguageCode = (typeof SUPPORTED_LANGUAGES)[number]['code']

const STORAGE_KEY = 'akort.language'
export const DEFAULT_LANGUAGE: LanguageCode = 'en'

function isSupported(value: string | null | undefined): value is LanguageCode {
  return SUPPORTED_LANGUAGES.some((language) => language.code === value)
}

/**
 * Dil secimi: once kullanicinin acik tercihi, sonra tarayici dili, sonra
 * varsayilan (Ingilizce). Tarayici dili `tr-TR` gibi bolge ekli gelebilir;
 * yalnizca birincil alt etiket dikkate alinir.
 */
function detectLanguage(): LanguageCode {
  try {
    const stored = localStorage.getItem(STORAGE_KEY)
    if (isSupported(stored)) return stored
  } catch {
    // Gizli sekmede localStorage erisilemez olabilir; varsayilana dusulur.
  }
  const browser = typeof navigator === 'undefined' ? '' : navigator.language
  const primary = browser.split('-')[0]?.toLowerCase()
  return isSupported(primary) ? primary : DEFAULT_LANGUAGE
}

export function applyDocumentLanguage(code: string): void {
  const match = SUPPORTED_LANGUAGES.find((language) => language.code === code)
  if (typeof document !== 'undefined') {
    document.documentElement.lang = match?.htmlLang ?? DEFAULT_LANGUAGE
  }
  // Tarih, sayi ve yuzde bicimleri de dille birlikte degisir.
  setFormatLocale(code)
}

/**
 * Varsayilan dil (Ingilizce) giris paketindedir: yedek dildir ve eksik
 * anahtar ona duser. Digerleri ayri parca olarak yalnizca secildiginde iner;
 * iki sozluk birlikte giris paketinin yaklasik yarisini tutuyordu.
 */
const LOADERS: Record<Exclude<LanguageCode, 'en'>, () => Promise<unknown>> = {
  tr: () => import('./tr').then((module) => module.tr),
}

function isLoaded(code: LanguageCode): boolean {
  return code === DEFAULT_LANGUAGE || i18n.hasResourceBundle(code, 'translation')
}

/** Dilin sozlugunu (gerekirse) indirir; yuklu ise hemen doner. */
export async function loadLanguage(code: LanguageCode): Promise<void> {
  if (isLoaded(code)) return
  const resources = await LOADERS[code as Exclude<LanguageCode, 'en'>]()
  i18n.addResourceBundle(code, 'translation', resources, true, true)
}

export function changeLanguage(code: LanguageCode): void {
  try {
    localStorage.setItem(STORAGE_KEY, code)
  } catch {
    // Kalici olmasa da oturum icinde degisiklik gecerlidir.
  }
  // Sozluk yukluyse ayni anda degisir (ara durumda yedek dil gorunmez).
  if (isLoaded(code)) {
    void i18n.changeLanguage(code)
    return
  }
  void loadLanguage(code).then(() => i18n.changeLanguage(code))
}

const initial = detectLanguage()

void i18n.use(initReactI18next).init({
  resources: { en: { translation: en } },
  // Baslangic dili yuklenene kadar yedek dil; hazir olunca ona gecilir.
  lng: DEFAULT_LANGUAGE,
  fallbackLng: DEFAULT_LANGUAGE,
  supportedLngs: SUPPORTED_LANGUAGES.map((language) => language.code),
  interpolation: { escapeValue: false },
  returnNull: false,
})

applyDocumentLanguage(DEFAULT_LANGUAGE)
i18n.on('languageChanged', applyDocumentLanguage)

/**
 * Baslangic dili hazir oldugunda cozulur. Uygulama bundan sonra cizilir;
 * Turkce kullanici once Ingilizce ekrani gormez. Sozluk inemezse yedek
 * dille devam edilir.
 */
export const i18nReady: Promise<void> = loadLanguage(initial)
  .then(() => i18n.changeLanguage(initial))
  .then(() => undefined)
  .catch(() => undefined)

export default i18n
