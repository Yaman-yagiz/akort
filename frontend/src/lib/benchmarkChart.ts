import { tooltipNumber } from '@/lib/chartTooltip'
import { formatDecimal } from '@/lib/format'

/**
 * Kapasite olcumu grafiginin ipucu metinleri. Recharts bunlari yalnizca imlec
 * cubugun uzerindeyken cagirir; ayri tutulur ki test edilebilsin (jsdom'da
 * grafigin boyutu sifirdir).
 */
export function throughputTooltip(t: (key: string) => string) {
  return {
    label: (label: unknown) => `${t('inference.benchmark.columns.concurrency')}: ${String(label)}`,
    value: (value: unknown): [string, string] => [
      `${formatDecimal(tooltipNumber(value), 1)} ${t('inference.benchmark.chartUnit')}`,
      t('inference.benchmark.columns.total'),
    ],
  }
}
