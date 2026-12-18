import { tooltipNumber } from '@/lib/chartTooltip'
import { formatDecimal } from '@/lib/format'

/**
 * Tooltip texts of the capacity benchmark chart. Recharts calls these only while
 * the cursor is over a bar; they are kept separate so they can be tested (in jsdom
 * the chart's size is zero).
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
