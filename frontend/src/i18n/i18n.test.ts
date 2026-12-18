import { describe, expect, it, vi } from 'vitest'
import i18n, { DEFAULT_LANGUAGE, SUPPORTED_LANGUAGES, changeLanguage } from './index'
import { en } from './en'
import { tr } from './tr'

type Tree = Record<string, unknown>

/** Turns a nested object into a list of flattened "a.b.c" keys. */
function flatten(value: Tree, prefix = ''): string[] {
  return Object.entries(value).flatMap(([key, child]) => {
    const path = prefix ? `${prefix}.${key}` : key
    if (child !== null && typeof child === 'object') return flatten(child as Tree, path)
    return [path]
  })
}

const enKeys = flatten(en as unknown as Tree)
const trKeys = flatten(tr as unknown as Tree)

describe('translation files', () => {
  it('the default language is English', () => {
    expect(DEFAULT_LANGUAGE).toBe('en')
    expect(i18n.options.fallbackLng).toContain('en')
  })

  it('the supported languages are registered', () => {
    const codes = SUPPORTED_LANGUAGES.map((language) => language.code)
    expect(codes).toEqual(['en', 'tr'])
    for (const code of codes) {
      expect(i18n.options.resources?.[code]?.translation).toBeDefined()
    }
  })

  it('the key sets of the two languages are exactly the same', () => {
    // A key with a missing translation shows the raw key name to the user.
    const missingInTr = enKeys.filter((key) => !trKeys.includes(key))
    const missingInEn = trKeys.filter((key) => !enKeys.includes(key))
    expect(missingInTr, `missing in tr.ts: ${missingInTr.join(', ')}`).toEqual([])
    expect(missingInEn, `missing in en.ts: ${missingInEn.join(', ')}`).toEqual([])
  })

  it('no value is empty', () => {
    for (const [language, bundle] of [
      ['en', en],
      ['tr', tr],
    ] as const) {
      const empty = flatten(bundle as unknown as Tree).filter((key) => {
        const value = key
          .split('.')
          .reduce<unknown>((node, part) => (node as Tree)?.[part], bundle as unknown)
        return typeof value !== 'string' || value.trim() === ''
      })
      expect(empty, `${language}: empty value ${empty.join(', ')}`).toEqual([])
    }
  })

  it('the placeholders are the same in both languages', () => {
    // If {{count}} exists in one language it must exist in the other; otherwise the number is lost.
    const placeholders = (text: string) => (text.match(/{{\s*\w+\s*}}/g) ?? []).sort()
    const mismatched: string[] = []
    for (const key of enKeys) {
      const read = (bundle: unknown) =>
        key.split('.').reduce<unknown>((node, part) => (node as Tree)?.[part], bundle)
      const enValue = read(en)
      const trValue = read(tr)
      if (typeof enValue !== 'string' || typeof trValue !== 'string') continue
      if (JSON.stringify(placeholders(enValue)) !== JSON.stringify(placeholders(trValue))) {
        mismatched.push(key)
      }
    }
    expect(mismatched, `placeholder mismatch: ${mismatched.join(', ')}`).toEqual([])
  })

  it('every key written by name in the code has a translation', () => {
    // A key on the wrong branch (e.g. under `datasets.import` instead of
    // `exports.publish`) shows up on screen as the raw key name.
    const sources = import.meta.glob<string>(['../**/*.{ts,tsx}', '!../**/*.test.{ts,tsx}'], {
      query: '?raw',
      import: 'default',
      eager: true,
    })
    const known = new Set(enKeys)
    const exists = (key: string) =>
      known.has(key) || known.has(`${key}_one`) || known.has(`${key}_other`)
    const missing: string[] = []
    for (const [file, text] of Object.entries(sources)) {
      if (file.includes('/i18n/')) continue
      for (const match of text.matchAll(/\bt\(\s*'([a-z][\w]*(?:\.[\w-]+)+)'/g)) {
        const key = match[1]!
        if (!exists(key)) missing.push(`${file}: ${key}`)
      }
    }
    expect(missing, `key without a translation:\n${missing.join('\n')}`).toEqual([])
  })

  it('changing the language also changes the document language', async () => {
    await i18n.changeLanguage('tr')
    expect(document.documentElement.lang).toBe('tr')
    expect(i18n.t('app.tagline')).toBe(tr.app.tagline)

    await i18n.changeLanguage('en')
    expect(document.documentElement.lang).toBe('en')
    expect(i18n.t('app.tagline')).toBe(en.app.tagline)
  })
})

describe('lazy dictionary', () => {
  it('when switching to a language that is not loaded the dictionary loads first, then the language changes', async () => {
    await i18n.changeLanguage('en')
    i18n.removeResourceBundle('tr', 'translation')
    expect(i18n.hasResourceBundle('tr', 'translation')).toBe(false)

    changeLanguage('tr')
    await vi.waitFor(() => expect(i18n.language).toBe('tr'))
    expect(i18n.hasResourceBundle('tr', 'translation')).toBe(true)
    expect(i18n.t('app.close')).toBe(tr.app.close)
    await i18n.changeLanguage('en')
  })
})
