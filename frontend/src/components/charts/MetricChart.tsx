import { useMemo } from 'react'
import {
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'
import { downsampleMinMax } from '@/components/charts/downsample'
import { tooltipName, tooltipNumber } from '@/lib/chartTooltip'
import { currentLocale, formatDecimal } from '@/lib/format'

const axisFormatters = new Map<string, Intl.NumberFormat>()

function axisFormatter(options: Intl.NumberFormatOptions): Intl.NumberFormat {
  const key = `${currentLocale()}|${JSON.stringify(options)}`
  let formatter = axisFormatters.get(key)
  if (!formatter) {
    formatter = new Intl.NumberFormat(currentLocale(), options)
    axisFormatters.set(key, formatter)
  }
  return formatter
}

function scientific(value: number, digits: number): string {
  // "1.2E15" -> "1.2e15" (tr: "1,2e15"): kucuk harf eksende daha az yer tutar.
  return axisFormatter({ notation: 'scientific', maximumFractionDigits: digits })
    .format(value)
    .replace('E', 'e')
}

/**
 * Eksen etiketi: buyuk ve cok kucuk sayilar kisaltilir.
 *
 * `train/total_flos` (~1e15) `formatDecimal(value, 3)` ile
 * "1.000.000.000.000.000,000" oluyor, 56 piksellik eksende ".000,00" diye
 * kesiliyordu. Etiket en fazla ~6 karakter kalir.
 */
export function formatAxisNumber(value: number): string {
  if (!Number.isFinite(value)) return '—'
  const magnitude = Math.abs(value)
  if (magnitude === 0) return '0'
  if (magnitude >= 1e5 || magnitude < 1e-3) return scientific(value, 1)
  return axisFormatter({
    maximumFractionDigits: magnitude >= 100 ? 0 : magnitude >= 1 ? 2 : 3,
  }).format(value)
}

/** Ipucu ve tek nokta degeri: hassas ama okunur (buyuk sayida bilimsel gosterim). */
export function formatMetricNumber(value: number | null | undefined): string {
  if (value === null || value === undefined || !Number.isFinite(value)) return '—'
  if (Math.abs(value) >= 1e6) return scientific(value, 3)
  return formatDecimal(value, 5)
}

/**
 * Seri basina cizilen en fazla nokta. Grafik ~1000 piksel genisliginde;
 * fazlasi gorunmez ama her render'da Recharts'a (SVG) yuk olur. Sunucu zaten
 * seyreltilmis seri gonderir (`max_points`); canli akisla uzayan seri burada
 * ayni kuralla (min/max, ilk/son nokta dahil) kirpilir.
 */
export const MAX_CHART_POINTS = 1200

/**
 * Seri kimligi paleti: sabit sirada, DONGUSEL DEGIL.
 *
 * Eskiden durum renkleri (ok/warn/danger) seri kimligi olarak
 * kullaniliyordu ve palet dongusel tekrar ediyordu. Dogrulayici iki
 * temada da dusuruyordu (acik temada mavi ile turkuaz normal gorusle
 * bile ayirt edilemiyordu: dE 14.3 < 15). Yeni palet iki temada da
 * gecer; renk degerleri `index.css` icinde tema basina tanimli.
 */
const SERIES_COLORS = Array.from({ length: 8 }, (_, index) => `hsl(var(--series-${index + 1}))`)

/** Sekizden fazla seri: renk TEKRARLANMAZ, son yuva "diger" icin notr kalir. */
export function seriesColor(index: number): string {
  return SERIES_COLORS[index] ?? 'hsl(var(--ink-faint))'
}

export interface ChartSeries {
  key: string
  label: string
  points: Array<{ step: number; value: number }>
}

interface ChartRow {
  step: number
  [seriesKey: string]: number | undefined
}

export function mergeSeries(series: ChartSeries[]): ChartRow[] {
  const byStep = new Map<number, ChartRow>()
  let ordered = true
  let lastStep = -Infinity
  for (const item of series) {
    let previous = -Infinity
    for (const point of item.points) {
      let row = byStep.get(point.step)
      if (row === undefined) {
        row = { step: point.step }
        byStep.set(point.step, row)
        // Tek seri ya da seriler ayni adimlarda ilerliyorsa ekleme sirasi zaten
        // artan adim sirasidir; o durumda siralama atlanir.
        if (point.step < lastStep) ordered = false
        lastStep = point.step
      }
      if (point.step < previous) ordered = false
      previous = point.step
      // Ayni adimda ikinci bir deger (canli akista tekrar gelen nokta ya da
      // eski kosucularin son adima yazdigi en iyi checkpoint olcumu) o adimin
      // olcumunun yerine gecmez: ilk deger kalir.
      if (row[item.key] === undefined) row[item.key] = point.value
    }
  }
  const rows = [...byStep.values()]
  return ordered ? rows : rows.sort((a, b) => a.step - b.step)
}

/** Seri basina en fazla `maxPoints` nokta (min/max kovalari; ilk/son dahil). */
export function limitSeries(series: ChartSeries[], maxPoints = MAX_CHART_POINTS): ChartSeries[] {
  return series.map((item) =>
    item.points.length <= maxPoints
      ? item
      : { ...item, points: downsampleMinMax(item.points, maxPoints, (point) => point.value) },
  )
}

/** Bu kadar ya da daha az olcumlu seri seyrek sayilir. */
export const SPARSE_POINTS = 24

/**
 * Seyrek seriler (degerlendirme her N adimda bir) noktalariyla ve duz
 * cizgiyle cizilir. Uc olcum arasina yumusak bir egri cekmek, olculmemis ara
 * degerler varmis gibi okunuyordu; tek noktali seri ise cizgi olarak hic
 * gorunmez.
 */
export function needsDots(series: ChartSeries): boolean {
  return series.points.length <= SPARSE_POINTS
}

export function MetricChart({
  series,
  height = 260,
  xLabel,
  logScale,
}: {
  series: ChartSeries[]
  height?: number
  xLabel?: string
  logScale?: boolean
}) {
  // Birlestirme yalnizca seri degisince yapilir; eskiden her render'da (tema,
  // tooltip, ust bilesen) tum noktalar yeniden siralaniyordu.
  const data = useMemo(() => mergeSeries(limitSeries(series)), [series])
  if (data.length === 0) return null
  // Tum veri tek adimdaysa eksen araligi sifir olur ve nokta cizilmez.
  const only = data.length === 1 ? data[0]!.step : null

  return (
    <ResponsiveContainer width="100%" height={height}>
      <LineChart data={data} margin={{ top: 8, right: 12, bottom: 4, left: -8 }}>
        <CartesianGrid stroke="hsl(var(--line))" strokeDasharray="2 4" vertical={false} />
        <XAxis
          dataKey="step"
          type="number"
          domain={only !== null ? [only - 1, only + 1] : ['dataMin', 'dataMax']}
          allowDecimals={false}
          stroke="hsl(var(--ink-faint))"
          tick={{ fontSize: 11 }}
          tickLine={false}
          axisLine={{ stroke: 'hsl(var(--line))' }}
          label={
            xLabel
              ? { value: xLabel, position: 'insideBottom', offset: -2, fontSize: 11 }
              : undefined
          }
        />
        <YAxis
          stroke="hsl(var(--ink-faint))"
          tick={{ fontSize: 11 }}
          tickLine={false}
          axisLine={false}
          width={56}
          scale={logScale ? 'log' : 'auto'}
          domain={logScale ? ['auto', 'auto'] : undefined}
          tickFormatter={(value: number) => formatAxisNumber(value)}
        />
        <Tooltip
          contentStyle={{
            background: 'hsl(var(--surface-raised))',
            border: '1px solid hsl(var(--line))',
            borderRadius: 8,
            fontSize: 12,
          }}
          labelStyle={{ color: 'hsl(var(--ink-muted))' }}
          formatter={(value, name) => [formatMetricNumber(tooltipNumber(value)), tooltipName(name)]}
        />
        {series.length > 1 && <Legend wrapperStyle={{ fontSize: 11 }} />}
        {series.map((item, index) => (
          <Line
            key={item.key}
            type={needsDots(item) ? 'linear' : 'monotone'}
            dataKey={item.key}
            name={item.label}
            stroke={seriesColor(index)}
            strokeWidth={1.75}
            dot={needsDots(item) ? { r: 3, strokeWidth: 0, fill: seriesColor(index) } : false}
            isAnimationActive={false}
            connectNulls
          />
        ))}
      </LineChart>
    </ResponsiveContainer>
  )
}
