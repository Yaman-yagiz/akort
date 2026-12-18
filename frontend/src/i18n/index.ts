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
 * Language choice: first the user's explicit preference, then the browser
 * language, then the default (English). The browser language can come with a
 * region, like `tr-TR`; only the primary subtag is considered.
 */
function detectLanguage(): LanguageCode {
  try {
    const stored = localStorage.getItem(STORAGE_KEY)
    if (isSupported(stored)) return stored
  } catch {
    // localStorage may be unavailable in a private tab; we fall back to the default.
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
  // Date, number and percent formats change with the language too.
  setFormatLocale(code)
}

/**
 * The default language (English) is in the entry bundle: it is the fallback
 * language, and missing keys fall back to it. Others download as separate chunks
 * only when selected; together the two dictionaries took about half the entry bundle.
 */
const LOADERS: Record<Exclude<LanguageCode, 'en'>, () => Promise<unknown>> = {
  tr: () => import('./tr').then((module) => module.tr),
}

function isLoaded(code: LanguageCode): boolean {
  return code === DEFAULT_LANGUAGE || i18n.hasResourceBundle(code, 'translation')
}

/** Downloads the language's dictionary (if needed); returns at once if loaded. */
export async function loadLanguage(code: LanguageCode): Promise<void> {
  if (isLoaded(code)) return
  const resources = await LOADERS[code as Exclude<LanguageCode, 'en'>]()
  i18n.addResourceBundle(code, 'translation', resources, true, true)
}

export function changeLanguage(code: LanguageCode): void {
  try {
    localStorage.setItem(STORAGE_KEY, code)
  } catch {
    // Even if not persisted, the change applies within the session.
  }
  // If the dictionary is loaded, it switches at once (no fallback language in between).
  if (isLoaded(code)) {
    void i18n.changeLanguage(code)
    return
  }
  void loadLanguage(code).then(() => i18n.changeLanguage(code))
}

const initial = detectLanguage()

void i18n.use(initReactI18next).init({
  resources: { en: { translation: en } },
  // The fallback language until the start language loads; it switches once ready.
  lng: DEFAULT_LANGUAGE,
  fallbackLng: DEFAULT_LANGUAGE,
  supportedLngs: SUPPORTED_LANGUAGES.map((language) => language.code),
  interpolation: { escapeValue: false },
  returnNull: false,
})

applyDocumentLanguage(DEFAULT_LANGUAGE)
i18n.on('languageChanged', applyDocumentLanguage)

/**
 * Resolves when the start language is ready. The app is drawn after that;
 * a Turkish user does not see the English screen first. If the dictionary
 * cannot be downloaded, the fallback language is used.
 */
export const i18nReady: Promise<void> = loadLanguage(initial)
  .then(() => i18n.changeLanguage(initial))
  .then(() => undefined)
  .catch(() => undefined)

export default i18n
