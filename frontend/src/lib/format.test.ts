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

describe('formatting helpers', () => {
  it('shows empty values as a dash', () => {
    expect(formatBytes(null)).toBe('—')
    expect(formatDecimal(undefined)).toBe('—')
    expect(formatDuration(null)).toBe('—')
    expect(shortId(null)).toBe('—')
  })

  it('scales byte values with binary (IEC) units', () => {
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

  it('writes VRAM values as MB/GB', () => {
    expect(formatVram(512)).toBe('512 MiB')
    expect(formatVram(8188)).toContain('GiB')
    expect(formatVram(8188)).not.toMatch(/\bGB\b/)
  })

  it('VRAM is written short on the chart axis (Spark: 124,542 MB was getting cut off)', () => {
    expect(formatVramTick(124542)).toBe('122 GiB')
    expect(formatVramTick(4096)).toBe('4 GiB')
    expect(formatVramTick(6144 + 512)).toBe('6.5 GiB')
    expect(formatVramTick(512)).toBe('512 MiB')
  })

  it('splits a duration with English units', () => {
    setFormatLocale('en')
    expect(formatDuration(45)).toBe('45 sec')
    expect(formatDuration(125)).toBe('2 min 5 sec')
    expect(formatDuration(7325)).toBe('2 hr 2 min')
  })

  it('splits a duration with Turkish units', () => {
    setFormatLocale('tr')
    expect(formatDuration(125)).toBe('2 dk. 5 sn.')
    expect(formatDuration(7325)).toBe('2 sa. 2 dk.')
  })

  it('turns very small numbers into scientific notation', () => {
    expect(formatDecimal(0.00002)).toContain('e-')
    setFormatLocale('en')
    expect(formatDecimal(1.04e-8)).toBe('1.04e-8')
    setFormatLocale('tr')
    expect(formatDecimal(1.04e-8)).toBe('1,04e-8')
  })

  it('the decimal separator depends on the language', () => {
    setFormatLocale('en')
    expect(formatDecimal(1.23456, 3)).toBe('1.235')
    setFormatLocale('tr')
    expect(formatDecimal(1.23456, 3)).toBe('1,235')
  })

  it("places the percent sign by the language's rule", () => {
    setFormatLocale('en')
    expect(formatPercent(0.856, 1)).toBe('85.6%')
    setFormatLocale('tr')
    expect(formatPercent(0.856, 1)).toBe('%85,6')
  })

  it('percentages in the 0-100 range are written by the same rule', () => {
    // Disk "%80.1" (dot, Turkish sign) and "80%" elsewhere stood side by side;
    // a single helper produces a consistent format in both languages.
    setFormatLocale('en')
    expect(formatPercentPoints(80.14, 1)).toBe('80.1%')
    setFormatLocale('tr')
    expect(formatPercentPoints(80.14, 1)).toBe('%80,1')
    expect(formatPercentPoints(null)).toBe('—')
  })

  it('abbreviates the parameter count', () => {
    expect(formatParamCount(494_000_000)).toBe('494M')
    expect(formatParamCount(1_540_000_000)).toBe('1.5B')
    expect(formatParamCount(null)).toBe('—')
  })
})
