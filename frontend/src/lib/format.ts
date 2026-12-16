/**
 * Yerellestirilmis bicimlendirme yardimcilari.
 *
 * Aktif dil calisma zamaninda degisir, bu yuzden hicbir Intl nesnesi modul
 * yuklenirken sabitlenmez. Intl nesnesi olusturmak pahalidir; her dil icin
 * bir kez olusturulup onbellege alinir.
 *
 * Bu modul i18n'i ICE AKTARMAZ (dongusel bagimlilik olurdu); dil degisimini
 * `setFormatLocale` ile disaridan alir.
 */

const FALLBACK_LOCALE = 'en-US'
const LOCALE_BY_LANGUAGE: Record<string, string> = {
  en: 'en-US',
  tr: 'tr-TR',
}

let activeLocale = FALLBACK_LOCALE

/** i18n dili degistiginde cagirilir (bkz. `src/i18n/index.ts`). */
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
    // toExponential dile bakmaz: Turkce'de "1,04e-8" yerine "1.04e-8" cikiyordu.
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
 * Yuzde isareti konumu dile gore degisir: Ingilizce'de "50%", Turkce'de
 * "%50". `style: 'percent'` bunu CLDR verisinden dogru sekilde uretir.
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
 * 0-100 araliginda gelen yuzdeler icin (disk `used_percent` gibi).
 *
 * Elle yazilan `%${x.toFixed(1)}` Ingilizce arayuzde de "%80.1" uretiyor,
 * baska yerlerde "80%" ile yan yana duruyordu. Tek yol: `formatPercent`.
 */
export function formatPercentPoints(value: number | null | undefined, digits = 1): string {
  if (value === null || value === undefined || Number.isNaN(value)) return '—'
  return formatPercent(value / 100, digits)
}

/**
 * Ikili (1024 tabanli) birimler IEC adlariyla: KiB, MiB, GiB, TiB.
 *
 * Eskiden 1024'e bolup "GB" yaziliyordu; sunucu da kota ve disk sinirlarini
 * `GB = 1024**3` ile hesapliyor (aslinda GiB). Ayni sayi `df -h` ya da
 * Docker Desktop'ta (1000 tabanli GB) farkli gorunuyor, kullanici hangisinin
 * dogru oldugunu bilemiyordu. Birim adi artik hesabin kendisini soyler.
 * Disa aktarim logu da ayni birimi yazar (training/export/common.human_size).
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
 * `narrow` bicim Turkce'de belirsizdir: saat "s", saniye "sn" olur ve ikisi
 * karisir. `short` her iki dilde de ayirt edilebilir ("2 hr" / "2 sa.").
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
 * Bellek (VRAM/RAM) degeri. Sunucu ve NVML/torch bellegi 1024 tabanli
 * "MB" (aslinda MiB) olarak verir; etiket de ikili birimdir (MiB/GiB),
 * `formatBytes` ile ayni tanim. Eskiden 1024'e bolunup "GB" yaziliyordu.
 */
export function formatVram(megabytes: number | null | undefined): string {
  if (megabytes === null || megabytes === undefined) return '—'
  // Fark (tahmin - olcum) negatif olabilir: isaret basa, birim mutlak degere gore.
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
 * Grafik ekseni icin kisa VRAM etiketi. Ham MB bes-alti haneye ulasiyor ve eksen
 * genisligine sigmiyordu (Spark, 124.542 MB: ".24542" gorunuyordu).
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

/** Saniyede uretilen token gibi hiz degerleri icin. */
export function formatRate(value: number | null | undefined, suffix: string): string {
  if (value === null || value === undefined || Number.isNaN(value)) return '—'
  return `${numberFormatter({ maximumFractionDigits: 1 }).format(value)} ${suffix}`
}
