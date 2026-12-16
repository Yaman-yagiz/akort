/**
 * Kosu grafiklerinin plani: hangi seri hangi grafige duser (BUG-ui-10).
 *
 * Bilesen dosyasindan ayri: saf fonksiyonlar test edilir ve hizli yenileme
 * (fast refresh) yalnizca bilesen ihrac eden dosyalarda calisir.
 */
import type { ChartSeries } from '@/components/charts/MetricChart'
import type { MetricGroup } from '@/lib/metrics'
import { isLossKey, splitRunSeries } from './lifecycle'

/** Tum noktalari 0..1 araliginda: oran metrigi (f1, accuracy, precision...). */
export function isUnitIntervalSeries(series: ChartSeries): boolean {
  return (
    series.points.length > 0 && series.points.every((point) => point.value >= 0 && point.value <= 1)
  )
}

export interface RunChartPlan {
  primary: ChartSeries | null
  /** Birincil metrik loss ailesindense loss serileri onun grafigine eklenir. */
  primaryWithLoss: boolean
  loss: ChartSeries[]
  /** Grup basina grafik listesi; her grafik ayni olcekteki serileri tasir. */
  charts: Record<MetricGroup, ChartSeries[][]>
}

/**
 * Kural: tek eksen, ama olcekleri farkli metrikler ayni grafige konmaz.
 * - Birincil metrik (sunucuda belirlenir) kendi grafiginde.
 * - Loss ailesi (train/loss, eval/loss) tek grafikte.
 * - 0..1 araligindaki degerlendirme metrikleri tek grafikte; araligi
 *   asanlar (perplexity gibi) kendi kucuk grafiginde.
 * - Sistem/sayac metrikleri (`isSystemMetric`: total_flos, runtime,
 *   *_per_second, epoch, learning_rate, grad_norm) her biri kendi kucuk
 *   grafiginde; hicbiri kalite serileriyle ayni eksene cizilmez. Eskiden
 *   `train/total_flos` (~1e15) digerleriyle ayni eksendeydi: etiketler
 *   kesiliyor, kalite cizgileri sifira yapisiyordu.
 */
export function planRunCharts(
  series: ChartSeries[],
  primaryKey: string | null | undefined,
): RunChartPlan {
  const split = splitRunSeries(series, primaryKey)
  const bounded = split.groups.evaluation.filter(isUnitIntervalSeries)
  const unbounded = split.groups.evaluation.filter((item) => !isUnitIntervalSeries(item))
  return {
    primary: split.primary,
    primaryWithLoss: Boolean(split.primary && isLossKey(split.primary.key)),
    loss: split.loss,
    charts: {
      evaluation: [...(bounded.length > 0 ? [bounded] : []), ...unbounded.map((item) => [item])],
      training: split.groups.training.map((item) => [item]),
      system: split.groups.system.map((item) => [item]),
    },
  }
}
