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
  // "1.2E15" -> "1.2e15" (tr: "1,2e15"): lowercase takes less room on the axis.
  return axisFormatter({ notation: 'scientific', maximumFractionDigits: digits })
    .format(value)
    .replace('E', 'e')
}

/**
 * Axis label: very large and very small numbers are shortened.
 *
 * `train/total_flos` (~1e15) became "1.000.000.000.000.000,000" with
 * `formatDecimal(value, 3)` and was cut to ".000,00" on the 56-pixel axis.
 * The label stays at most ~6 characters.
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

/** Tooltip and single-point value: precise but readable (scientific notation for large numbers). */
export function formatMetricNumber(value: number | null | undefined): string {
  if (value === null || value === undefined || !Number.isFinite(value)) return '—'
  if (Math.abs(value) >= 1e6) return scientific(value, 3)
  return formatDecimal(value, 5)
}

/**
 * Maximum number of points drawn per series. The chart is ~1000 pixels wide;
 * more points are invisible but load Recharts (SVG) on every render. The
 * server already sends a downsampled series (`max_points`); a series that grows
 * with the live stream is trimmed here with the same rule (min/max, first/last
 * point included).
 */
export const MAX_CHART_POINTS = 1200

/**
 * Series identity palette: fixed order, NOT CYCLIC.
 *
 * The status colours (ok/warn/danger) used to serve as series identity and
 * the palette repeated cyclically. The validator failed it in both themes
 * (in the light theme blue and teal could not be told apart even with
 * normal vision: dE 14.3 < 15). The new palette passes in both themes; the
 * colour values are defined per theme in `index.css`.
 */
const SERIES_COLORS = Array.from({ length: 8 }, (_, index) => `hsl(var(--series-${index + 1}))`)

/** More than eight series: colours are NOT REPEATED, the last slot stays neutral for "other". */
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
        // With a single series, or when the series advance on the same steps, insertion
        // order is already ascending step order; sorting is skipped in that case.
        if (point.step < lastStep) ordered = false
        lastStep = point.step
      }
      if (point.step < previous) ordered = false
      previous = point.step
      // A second value at the same step (a point repeated by the live stream, or the
      // best-checkpoint measurement that old runners wrote to the last step) does not
      // replace that step's measurement: the first value stays.
      if (row[item.key] === undefined) row[item.key] = point.value
    }
  }
  const rows = [...byStep.values()]
  return ordered ? rows : rows.sort((a, b) => a.step - b.step)
}

/** At most `maxPoints` points per series (min/max buckets; first/last included). */
export function limitSeries(series: ChartSeries[], maxPoints = MAX_CHART_POINTS): ChartSeries[] {
  return series.map((item) =>
    item.points.length <= maxPoints
      ? item
      : { ...item, points: downsampleMinMax(item.points, maxPoints, (point) => point.value) },
  )
}

/** A series with this many measurements or fewer counts as sparse. */
export const SPARSE_POINTS = 24

/**
 * Sparse series (evaluation every N steps) are drawn with their points and
 * straight lines. A smooth curve through three measurements read as if there
 * were unmeasured values in between; a single-point series does not show as a
 * line at all.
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
  // Merging happens only when the series change; previously all points were re-sorted
  // on every render (theme, tooltip, parent component).
  const data = useMemo(() => mergeSeries(limitSeries(series)), [series])
  if (data.length === 0) return null
  // If all data is on a single step the axis range is zero and the point is not drawn.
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
