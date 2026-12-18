import { afterEach, describe, expect, it } from 'vitest'
import {
  formatBytes,
  formatDecimal,
  formatDuration,
  formatParamCount,
  formatPercent,
  formatPercentPoints,
  formatVram,
  formatVramTick,
  setFormatLocale,
  shortId,
} from './format'

afterEach(() => {
  // The default language is English; every test picks its language explicitly.
  setFormatLocale('en')
})

describe('bicimlendirme yardimcilari', () => {
  it('bos degerleri tire ile gosterir', () => {
    expect(formatBytes(null)).toBe('—')
    expect(formatDecimal(undefined)).toBe('—')
    expect(formatDuration(null)).toBe('—')
    expect(shortId(null)).toBe('—')
  })

  it('bayt degerlerini ikili (IEC) birimlerle olceklendirir', () => {
    // The calculation is base 1024; the unit name says so too (the same number as
    // the server's `GB = 1024**3` definition, with the correct name).
    expect(formatBytes(0)).toBe('0 B')
    expect(formatBytes(512)).toBe('512 B')
    expect(formatBytes(1024)).toBe('1 KiB')
    expect(formatBytes(1536)).toBe('1.5 KiB')
    expect(formatBytes(443.5 * 1024 ** 2)).toBe('443.5 MiB')
    expect(formatBytes(5 * 1024 ** 3)).toBe('5 GiB')
    expect(formatBytes(2 * 1024 ** 4)).toBe('2 TiB')
    // Live export (qa-clf-v1.zip): the log and the screen write the same unit.
    expect(formatBytes(91_826_611)).toBe('87.57 MiB')
    // Not a base-1000 "GB": 5e9 bytes is 4,66 GiB.
    expect(formatBytes(5e9)).toBe('4.66 GiB')
    expect(formatBytes(5 * 1024 ** 3)).not.toMatch(/\bGB\b/)
    setFormatLocale('tr')
    expect(formatBytes(1536)).toBe('1,5 KiB')
    setFormatLocale('en')
  })

  it('VRAM degerlerini MB/GB olarak yazar', () => {
    expect(formatVram(512)).toBe('512 MiB')
    expect(formatVram(8188)).toContain('GiB')
    expect(formatVram(8188)).not.toMatch(/\bGB\b/)
  })

  it('grafik ekseninde VRAM kisa yazilir (Spark: 124.542 MB kesiliyordu)', () => {
    expect(formatVramTick(124542)).toBe('122 GiB')
    expect(formatVramTick(4096)).toBe('4 GiB')
    expect(formatVramTick(6144 + 512)).toBe('6.5 GiB')
    expect(formatVramTick(512)).toBe('512 MiB')
  })

  it('sureyi Ingilizce birimlerle boler', () => {
    setFormatLocale('en')
    expect(formatDuration(45)).toBe('45 sec')
    expect(formatDuration(125)).toBe('2 min 5 sec')
    expect(formatDuration(7325)).toBe('2 hr 2 min')
  })

  it('sureyi Turkce birimlerle boler', () => {
    setFormatLocale('tr')
    expect(formatDuration(125)).toBe('2 dk. 5 sn.')
    expect(formatDuration(7325)).toBe('2 sa. 2 dk.')
  })

  it('cok kucuk sayilari bilimsel gosterime cevirir', () => {
    expect(formatDecimal(0.00002)).toContain('e-')
    setFormatLocale('en')
    expect(formatDecimal(1.04e-8)).toBe('1.04e-8')
    setFormatLocale('tr')
    expect(formatDecimal(1.04e-8)).toBe('1,04e-8')
  })

  it('ondalik ayiraci dile gore degisir', () => {
    setFormatLocale('en')
    expect(formatDecimal(1.23456, 3)).toBe('1.235')
    setFormatLocale('tr')
    expect(formatDecimal(1.23456, 3)).toBe('1,235')
  })

  it('yuzde isaretini dilin kuralina gore yerlestirir', () => {
    setFormatLocale('en')
    expect(formatPercent(0.856, 1)).toBe('85.6%')
    setFormatLocale('tr')
    expect(formatPercent(0.856, 1)).toBe('%85,6')
  })

  it('0-100 araligindaki yuzdeler ayni kuralla yazilir', () => {
    // Disk "%80.1" (dot, Turkish sign) and "80%" elsewhere stood side by side;
    // a single helper produces a consistent format in both languages.
    setFormatLocale('en')
    expect(formatPercentPoints(80.14, 1)).toBe('80.1%')
    setFormatLocale('tr')
    expect(formatPercentPoints(80.14, 1)).toBe('%80,1')
    expect(formatPercentPoints(null)).toBe('—')
  })

  it('parametre sayisini kisaltir', () => {
    expect(formatParamCount(494_000_000)).toBe('494M')
    expect(formatParamCount(1_540_000_000)).toBe('1.5B')
    expect(formatParamCount(null)).toBe('—')
  })
})
