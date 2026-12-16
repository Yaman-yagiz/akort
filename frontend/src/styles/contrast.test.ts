import { readFileSync } from 'node:fs'
import { describe, expect, it } from 'vitest'

// Arayuz gezintisi (WCAG AA) koyu temada metinlerin dortte birini 3,51:1 ile
// yakaladi: `ink-faint` kenar cubugu basliklarinda ve ikincil etiketlerde AA'nin
// (4,5:1) altindaydi. Metin tonlari her iki temada her yuzeyde AA'yi saglamali.
// Vitest CSS'i (?raw dahil) bos dize olarak verir; dosya kokten (frontend/) okunur.
const css = readFileSync(`${process.cwd()}/src/styles/index.css`, 'utf8')

function block(selector: string): Record<string, [number, number, number]> {
  const start = css.indexOf(selector)
  expect(start, selector).toBeGreaterThanOrEqual(0)
  const body = css.slice(css.indexOf('{', start) + 1, css.indexOf('}', start))
  const tokens: Record<string, [number, number, number]> = {}
  for (const match of body.matchAll(/--([\w-]+):\s*(\d+)\s+(\d+)%\s+(\d+)%;/g)) {
    tokens[match[1]] = [Number(match[2]), Number(match[3]), Number(match[4])]
  }
  return tokens
}

function rgb([h, s, l]: [number, number, number]): [number, number, number] {
  const sat = s / 100
  const light = l / 100
  const k = (n: number) => (n + h / 30) % 12
  const a = sat * Math.min(light, 1 - light)
  const f = (n: number) => light - a * Math.max(-1, Math.min(k(n) - 3, Math.min(9 - k(n), 1)))
  return [f(0), f(8), f(4)]
}

function luminance(color: [number, number, number]): number {
  const [r, g, b] = rgb(color).map((v) => (v <= 0.03928 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4))
  return 0.2126 * r + 0.7152 * g + 0.0722 * b
}

function ratio(a: [number, number, number], b: [number, number, number]): number {
  const [high, low] = [luminance(a), luminance(b)].sort((x, y) => y - x)
  return (high + 0.05) / (low + 0.05)
}

describe('tema metin kontrasti', () => {
  it.each([
    ['koyu', 'html.dark {'],
    ['acik', 'html.light {'],
  ])('%s temada metin, durum ve dugme tonlari her yuzeyde AA (4.5:1) saglar', (_, selector) => {
    const tokens = block(selector)
    for (const ink of ['ink', 'ink-muted', 'ink-faint']) {
      for (const surface of ['canvas', 'surface', 'surface-raised', 'surface-sunken']) {
        expect(ratio(tokens[ink], tokens[surface]), `${ink} / ${surface}`).toBeGreaterThanOrEqual(
          4.5,
        )
      }
    }
    // Durum ve sinyal tonlari metin olarak da kullanilir (baglanti, rozet, hata).
    for (const tone of ['signal', 'data', 'ok', 'warn', 'danger', 'info']) {
      for (const surface of ['canvas', 'surface', 'surface-raised', 'surface-sunken']) {
        expect(ratio(tokens[tone], tokens[surface]), `${tone} / ${surface}`).toBeGreaterThanOrEqual(
          4.5,
        )
      }
    }
    // Dolgulu dugmenin yazisi: birincil (signal-ink) ve tehlike (danger-ink).
    expect(ratio(tokens['signal-ink'], tokens.signal)).toBeGreaterThanOrEqual(4.5)
    expect(ratio(tokens['danger-ink'], tokens.danger)).toBeGreaterThanOrEqual(4.5)
    // Siralama korunur: soluk ton ikincilden daha az belirgindir.
    expect(ratio(tokens['ink-faint'], tokens.surface)).toBeLessThan(
      ratio(tokens['ink-muted'], tokens.surface),
    )
  })
})
