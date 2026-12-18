/**
 * Localized formatting helpers.
 *
 * The active language changes at runtime, so no Intl object is fixed when the
 * module loads. Creating an Intl object is expensive; it is created once per
 * language and cached.
 *
 * This module does NOT IMPORT i18n (that would be a circular dependency); it
 * gets the language change from outside via `setFormatLocale`.
 */

const FALLBACK_LOCALE = 'en-US'
const LOCALE_BY_LANGUAGE: Record<string, string> = {
  en: 'en-US',
  tr: 'tr-TR',
}

let activeLocale = FALLBACK_LOCALE

/** Called when the i18n language changes (see `src/i18n/index.ts`). */
export function setFormatLocale(language: string): void {
  activeLocale = LOCALE_BY_LANGUAGE[language.split('-')[0] ?? ''] ?? FALLBACK_LOCALE
}

export function currentLocale(): string {
  return activeLocale
}

const numberCache = new Map<string, Intl.NumberFormat>()
const dateCache = new Map<string, Intl.DateTimeFormat>()
const relativeCache = new Map<string, Intl.RelativeTimeFormat>()

function numberFormatter(options: Intl.NumberFormatOptions = {}): Intl.NumberFormat {
  const key = `${activeLocale}|${JSON.stringify(options)}`
  let formatter = numberCache.get(key)
  if (!formatter) {
    formatter = new Intl.NumberFormat(activeLocale, options)
    numberCache.set(key, formatter)
  }
  return formatter
}

function dateFormatter(options: Intl.DateTimeFormatOptions): Intl.DateTimeFormat {
  const key = `${activeLocale}|${JSON.stringify(options)}`
  let formatter = dateCache.get(key)
  if (!formatter) {
    formatter = new Intl.DateTimeFormat(activeLocale, options)
    dateCache.set(key, formatter)
  }
  return formatter
}

function relativeFormatter(): Intl.RelativeTimeFormat {
  let formatter = relativeCache.get(activeLocale)
  if (!formatter) {
    formatter = new Intl.RelativeTimeFormat(activeLocale, { numeric: 'auto' })
    relativeCache.set(activeLocale, formatter)
  }
  return formatter
}

export function formatNumber(value: number | null | undefined): string {
  if (value === null || value === undefined || Number.isNaN(value)) return '—'
  return numberFormatter().format(value)
}

export function formatDecimal(value: number | null | undefined, digits = 4): string {
  if (value === null || value === undefined || Number.isNaN(value)) return '—'
  if (Math.abs(value) < 0.0001 && value !== 0) {
    // toExponential ignores the language: Turkish showed "1.04e-8" instead of "1,04e-8".
    return numberFormatter({ notation: 'scientific', maximumFractionDigits: 2 })
      .format(value)
      .replace('E', 'e')
  }
  return numberFormatter({
    minimumFractionDigits: Math.min(2, digits),
    maximumFractionDigits: digits,
  }).format(value)
}

/**
 * The position of the percent sign depends on the language: "50%" in English,
 * "%50" in Turkish. `style: 'percent'` produces this correctly from CLDR data.
 */
export function formatPercent(value: number | null | undefined, digits = 1): string {
  if (value === null || value === undefined || Number.isNaN(value)) return '—'
  return numberFormatter({
    style: 'percent',
    minimumFractionDigits: digits,
    maximumFractionDigits: digits,
  }).format(value)
}

/**
 * For percentages that come in the 0-100 range (like disk `used_percent`).
 *
 * A hand-written `%${x.toFixed(1)}` produced "%80.1" in the English UI too,
 * and stood next to "80%" elsewhere. One way only: `formatPercent`.
 */
export function formatPercentPoints(value: number | null | undefined, digits = 1): string {
  if (value === null || value === undefined || Number.isNaN(value)) return '—'
  return formatPercent(value / 100, digits)
}

/**
 * Binary (base 1024) units with IEC names: KiB, MiB, GiB, TiB.
 *
 * It used to divide by 1024 and write "GB"; the server also computes quota and
 * disk limits with `GB = 1024**3` (really GiB). The same number looks different
 * in `df -h` or Docker Desktop (base-1000 GB), and users could not tell which
 * was right. The unit name now states the calculation itself.
 * The export log writes the same unit too (training/export/common.human_size).
 */
export function formatBytes(bytes: number | null | undefined): string {
  if (bytes === null || bytes === undefined || Number.isNaN(bytes)) return '—'
  if (bytes === 0) return '0 B'
  const units = ['B', 'KiB', 'MiB', 'GiB', 'TiB']
  const exponent = Math.min(units.length - 1, Math.floor(Math.log(bytes) / Math.log(1024)))
  const value = bytes / 1024 ** exponent
  const formatted = numberFormatter({
    minimumFractionDigits: 0,
    maximumFractionDigits: exponent === 0 ? 0 : 2,
  }).format(value)
  return `${formatted} ${units[exponent]}`
}

/**
 * The `narrow` style is ambiguous in Turkish: hour becomes "s", second "sn", and
 * the two get mixed up. `short` is distinguishable in both languages ("2 hr" / "2 sa.").
 */
function unit(value: number, name: 'hour' | 'minute' | 'second'): string {
  return numberFormatter({
    style: 'unit',
    unit: name,
    unitDisplay: 'short',
    maximumFractionDigits: 0,
  }).format(value)
}

export function formatDuration(seconds: number | null | undefined): string {
  if (seconds === null || seconds === undefined || Number.isNaN(seconds)) return '—'
  const total = Math.max(0, Math.round(seconds))
  const hours = Math.floor(total / 3600)
  const minutes = Math.floor((total % 3600) / 60)
  const secs = total % 60
  if (hours > 0) return `${unit(hours, 'hour')} ${unit(minutes, 'minute')}`
  if (minutes > 0) return `${unit(minutes, 'minute')} ${unit(secs, 'second')}`
  return unit(secs, 'second')
}

export function formatDateTime(value: string | Date | null | undefined): string {
  if (!value) return '—'
  const date = typeof value === 'string' ? new Date(value) : value
  if (Number.isNaN(date.getTime())) return '—'
  return dateFormatter({ dateStyle: 'short', timeStyle: 'short' }).format(date)
}

export function formatDate(value: string | Date | null | undefined): string {
  if (!value) return '—'
  const date = typeof value === 'string' ? new Date(value) : value
  if (Number.isNaN(date.getTime())) return '—'
  return dateFormatter({ dateStyle: 'medium' }).format(date)
}

export function formatTime(value: number | string | Date | null | undefined): string {
  if (value === null || value === undefined || value === '') return '—'
  const date = value instanceof Date ? value : new Date(value)
  if (Number.isNaN(date.getTime())) return '—'
  return dateFormatter({ hour: '2-digit', minute: '2-digit' }).format(date)
}

export function formatTimeWithSeconds(value: number | string | Date | null | undefined): string {
  if (value === null || value === undefined || value === '') return '—'
  const date = value instanceof Date ? value : new Date(value)
  if (Number.isNaN(date.getTime())) return '—'
  return dateFormatter({ hour: '2-digit', minute: '2-digit', second: '2-digit' }).format(date)
}

export function formatRelative(value: string | Date | null | undefined): string {
  if (!value) return '—'
  const date = typeof value === 'string' ? new Date(value) : value
  const diffSeconds = (Date.now() - date.getTime()) / 1000
  const relative = relativeFormatter()
  const thresholds: Array<[number, Intl.RelativeTimeFormatUnit]> = [
    [60, 'second'],
    [3600, 'minute'],
    [86400, 'hour'],
    [604800, 'day'],
    [2629800, 'week'],
    [31557600, 'month'],
  ]
  let previous = 1
  for (const [limit, unitName] of thresholds) {
    if (Math.abs(diffSeconds) < limit) {
      return relative.format(-Math.round(diffSeconds / previous), unitName)
    }
    previous = limit
  }
  return relative.format(-Math.round(diffSeconds / 31557600), 'year')
}

/**
 * A memory (VRAM/RAM) value. The server and NVML/torch report memory as base-1024
 * "MB" (really MiB); the label is a binary unit too (MiB/GiB), the same
 * definition as `formatBytes`. It used to divide by 1024 and write "GB".
 */
export function formatVram(megabytes: number | null | undefined): string {
  if (megabytes === null || megabytes === undefined) return '—'
  // The difference (estimate - measurement) can be negative: sign first, unit by absolute value.
  if (megabytes < 0) return `-${formatVram(-megabytes)}`
  if (megabytes >= 1024) {
    const value = numberFormatter({
      minimumFractionDigits: 0,
      maximumFractionDigits: 2,
    }).format(megabytes / 1024)
    return `${value} GiB`
  }
  return `${formatNumber(Math.round(megabytes))} MiB`
}

/**
 * Short VRAM label for a chart axis. Raw MB reached five-six digits and did not
 * fit the axis width (Spark, 124.542 MB: showed ".24542").
 */
export function formatVramTick(megabytes: number): string {
  if (megabytes >= 1024) {
    const gib = megabytes / 1024
    const value = numberFormatter({
      minimumFractionDigits: 0,
      maximumFractionDigits: gib >= 10 ? 0 : 1,
    }).format(gib)
    return `${value} GiB`
  }
  return `${formatNumber(Math.round(megabytes))} MiB`
}

export function shortId(value: string | null | undefined, length = 8): string {
  if (!value) return '—'
  return value.slice(0, length)
}

export function formatParamCount(count: number | null | undefined): string {
  if (!count) return '—'
  if (count >= 1e9) return `${(count / 1e9).toFixed(count >= 1e10 ? 0 : 1)}B`
  if (count >= 1e6) return `${Math.round(count / 1e6)}M`
  return formatNumber(count)
}

/** For speed values such as tokens generated per second. */
export function formatRate(value: number | null | undefined, suffix: string): string {
  if (value === null || value === undefined || Number.isNaN(value)) return '—'
  return `${numberFormatter({ maximumFractionDigits: 1 }).format(value)} ${suffix}`
}
