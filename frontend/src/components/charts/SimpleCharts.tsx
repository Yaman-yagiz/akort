import {
  Area,
  AreaChart,
  Bar,
  BarChart,
  CartesianGrid,
  ComposedChart,
  Line,
  LineChart,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'
import { tooltipName, tooltipNumber } from '@/lib/chartTooltip'
import {
  formatDecimal,
  formatNumber,
  formatPercent,
  formatTime,
  formatTimeWithSeconds,
  formatVram,
  formatVramTick,
} from '@/lib/format'
import { cn } from '@/lib/utils'

export function HistogramChart({
  data,
  height = 180,
  color = 'hsl(var(--data))',
}: {
  data: Array<{ from?: number; to?: number; bucket?: string; count: number }>
  height?: number
  color?: string
}) {
  const rows = data.map((item) => ({
    label: item.bucket ?? `${Math.round(item.from ?? 0)}`,
    count: item.count,
  }))
  return (
    <ResponsiveContainer width="100%" height={height}>
      <BarChart data={rows} margin={{ top: 4, right: 8, bottom: 0, left: -16 }}>
        <CartesianGrid stroke="hsl(var(--line))" strokeDasharray="2 4" vertical={false} />
        <XAxis
          dataKey="label"
          stroke="hsl(var(--ink-faint))"
          tick={{ fontSize: 10 }}
          tickLine={false}
          axisLine={{ stroke: 'hsl(var(--line))' }}
          interval="preserveStartEnd"
        />
        <YAxis
          stroke="hsl(var(--ink-faint))"
          tick={{ fontSize: 10 }}
          tickLine={false}
          axisLine={false}
          width={40}
        />
        <Tooltip
          contentStyle={{
            background: 'hsl(var(--surface-raised))',
            border: '1px solid hsl(var(--line))',
            borderRadius: 8,
            fontSize: 12,
          }}
          formatter={(value) => [formatNumber(tooltipNumber(value)), '']}
        />
        <Bar dataKey="count" fill={color} radius={[2, 2, 0, 0]} isAnimationActive={false} />
      </BarChart>
    </ResponsiveContainer>
  )
}

export function VramTimeSeries({
  data,
  capacityMb,
  usableMb,
  height = 200,
}: {
  data: Array<{ ts: string; vram_used_mb: number; utilization_percent?: number | null }>
  /** null if unknown: the capacity line is not drawn (no assumption is made). */
  capacityMb: number | null
  /** Warning line: share the model can be given (MiB); 85% of the total if not given. */
  usableMb?: number | null
  height?: number
}) {
  const rows = data.map((item) => ({
    time: new Date(item.ts).getTime(),
    vram: item.vram_used_mb,
    utilization: item.utilization_percent ?? null,
  }))
  return (
    <ResponsiveContainer width="100%" height={height}>
      <AreaChart data={rows} margin={{ top: 4, right: 8, bottom: 0, left: -4 }}>
        <defs>
          <linearGradient id="vramFill" x1="0" y1="0" x2="0" y2="1">
            <stop offset="0%" stopColor="hsl(var(--signal))" stopOpacity={0.35} />
            <stop offset="100%" stopColor="hsl(var(--signal))" stopOpacity={0.02} />
          </linearGradient>
        </defs>
        <CartesianGrid stroke="hsl(var(--line))" strokeDasharray="2 4" vertical={false} />
        <XAxis
          dataKey="time"
          type="number"
          domain={['dataMin', 'dataMax']}
          tickFormatter={(value: number) => formatTime(value)}
          stroke="hsl(var(--ink-faint))"
          tick={{ fontSize: 10 }}
          tickLine={false}
          axisLine={{ stroke: 'hsl(var(--line))' }}
        />
        <YAxis
          stroke="hsl(var(--ink-faint))"
          tick={{ fontSize: 10 }}
          tickLine={false}
          axisLine={false}
          width={56}
          tickFormatter={(value: number) => formatVramTick(value)}
          domain={capacityMb ? [0, capacityMb] : [0, 'auto']}
        />
        {capacityMb ? (
          <>
            <ReferenceLine
              y={capacityMb}
              stroke="hsl(var(--danger))"
              strokeDasharray="4 4"
              strokeWidth={1}
            />
            <ReferenceLine
              y={usableMb ?? capacityMb * 0.85}
              stroke="hsl(var(--warn))"
              strokeDasharray="3 5"
            />
          </>
        ) : null}
        <Tooltip
          contentStyle={{
            background: 'hsl(var(--surface-raised))',
            border: '1px solid hsl(var(--line))',
            borderRadius: 8,
            fontSize: 12,
          }}
          labelFormatter={(value) => formatTimeWithSeconds(tooltipNumber(value))}
          formatter={(value) => [formatVram(tooltipNumber(value)), 'VRAM']}
        />
        <Area
          type="monotone"
          dataKey="vram"
          stroke="hsl(var(--signal))"
          strokeWidth={1.5}
          fill="url(#vramFill)"
          isAnimationActive={false}
        />
      </AreaChart>
    </ResponsiveContainer>
  )
}

export function CurveChart({
  points,
  xKey,
  yKey,
  xLabel,
  yLabel,
  diagonal,
  height = 220,
  curve = 'linear',
  dots = false,
}: {
  points: Array<Record<string, number>>
  xKey: string
  yKey: string
  xLabel: string
  yLabel: string
  diagonal?: boolean
  height?: number
  /**
   * Between points: `linear` (ROC, reliability) or `stepBefore` (PR: average
   * precision is the area under the step function). Previously all were drawn
   * `monotone`; smooth curves suggested unmeasured values in between.
   */
  curve?: 'linear' | 'stepBefore'
  /** Sparse measurements (reliability bins) are also shown as points. */
  dots?: boolean
}) {
  return (
    <ResponsiveContainer width="100%" height={height}>
      <LineChart data={points} margin={{ top: 8, right: 12, bottom: 12, left: -8 }}>
        <CartesianGrid stroke="hsl(var(--line))" strokeDasharray="2 4" />
        <XAxis
          dataKey={xKey}
          type="number"
          domain={[0, 1]}
          stroke="hsl(var(--ink-faint))"
          tick={{ fontSize: 10 }}
          label={{ value: xLabel, position: 'insideBottom', offset: -6, fontSize: 10 }}
        />
        <YAxis
          type="number"
          domain={[0, 1]}
          stroke="hsl(var(--ink-faint))"
          tick={{ fontSize: 10 }}
          width={44}
          label={{ value: yLabel, angle: -90, position: 'insideLeft', fontSize: 10 }}
        />
        <Tooltip
          contentStyle={{
            background: 'hsl(var(--surface-raised))',
            border: '1px solid hsl(var(--line))',
            borderRadius: 8,
            fontSize: 12,
          }}
          formatter={(value) => formatDecimal(tooltipNumber(value), 4)}
        />
        {diagonal && (
          <ReferenceLine
            segment={[
              { x: 0, y: 0 },
              { x: 1, y: 1 },
            ]}
            stroke="hsl(var(--line-strong))"
            strokeDasharray="4 4"
          />
        )}
        <Line
          type={curve}
          dataKey={yKey}
          stroke="hsl(var(--signal))"
          strokeWidth={1.75}
          dot={dots ? { r: 3, strokeWidth: 0, fill: 'hsl(var(--signal))' } : false}
          isAnimationActive={false}
        />
      </LineChart>
    </ResponsiveContainer>
  )
}

export function ConfusionMatrix({
  matrix,
  labels,
  onCellClick,
}: {
  matrix: number[][]
  labels: string[]
  onCellClick?: (actual: string, predicted: string) => void
}) {
  const max = Math.max(1, ...matrix.flat())
  return (
    <div className="overflow-x-auto">
      <table className="text-xs">
        <thead>
          <tr>
            <th className="px-2 py-1" />
            {labels.map((label) => (
              <th key={label} className="label-caps px-2 py-1 text-center">
                {label}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {matrix.map((row, rowIndex) => (
            <tr key={labels[rowIndex]}>
              <th className="label-caps whitespace-nowrap px-2 py-1 text-right">
                {labels[rowIndex]}
              </th>
              {row.map((value, columnIndex) => {
                const intensity = value / max
                const isDiagonal = rowIndex === columnIndex
                return (
                  <td key={columnIndex} className="p-0.5">
                    <button
                      type="button"
                      onClick={() =>
                        onCellClick?.(labels[rowIndex] ?? '', labels[columnIndex] ?? '')
                      }
                      disabled={!onCellClick || value === 0}
                      className={cn(
                        'flex h-11 w-16 items-center justify-center rounded-sm font-mono text-xs transition-transform',
                        onCellClick && value > 0 && 'hover:scale-[1.04] cursor-pointer',
                      )}
                      // Text is `ink` in every cell, background at most 55%: before, the densest
                      // diagonal cell had 3.94 and middle cells (ink-muted) 4.0-4.2 (WCAG AA 4.5).
                      style={{
                        background: isDiagonal
                          ? `hsl(var(--ok) / ${0.12 + intensity * 0.43})`
                          : `hsl(var(--danger) / ${0.08 + intensity * 0.47})`,
                        color: 'hsl(var(--ink))',
                      }}
                    >
                      {value}
                    </button>
                  </td>
                )
              })}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}

export function DistributionBar({
  distribution,
  className,
}: {
  distribution: Record<string, number>
  className?: string
}) {
  const entries = Object.entries(distribution)
  const total = entries.reduce((sum, [, value]) => sum + value, 0) || 1
  const colors = [
    'bg-signal',
    'bg-data',
    'bg-info',
    'bg-warn',
    'bg-ok',
    'bg-danger',
    'bg-line-strong',
  ]
  return (
    <div className={cn('space-y-2', className)}>
      <div className="flex h-2.5 overflow-hidden rounded-full bg-surface-sunken">
        {entries.map(([label, value], index) => (
          <div
            key={label}
            className={colors[index % colors.length]}
            style={{ width: `${(value / total) * 100}%` }}
            title={`${label}: ${value}`}
          />
        ))}
      </div>
      <div className="flex flex-wrap gap-x-4 gap-y-1">
        {entries.map(([label, value], index) => (
          <span key={label} className="flex items-center gap-1.5 text-2xs text-ink-muted">
            <span className={cn('h-2 w-2 rounded-xs', colors[index % colors.length])} aria-hidden />
            <span className="text-ink">{label}</span>
            <span className="font-mono text-ink-faint">
              {formatNumber(value)} · {formatPercent(value / total)}
            </span>
          </span>
        ))}
      </div>
    </div>
  )
}

export interface TrendPointDatum {
  label: string
  value: number
  band?: [number, number] | null
  noise?: boolean | null
}

/**
 * Score of one evaluation set across versions.
 *
 * The shading under the line is the confidence interval and is not decoration
 * here: if the movement between two points is smaller than the width of the
 * intervals, the ups and downs on the chart are not a real change. A trend
 * chart that does not draw the interval makes noise look like progress.
 */
export function TrendChart({
  data,
  bandLabel,
  height = 240,
  lowerIsBetter = false,
}: {
  data: TrendPointDatum[]
  /** Series name of the confidence band in the tooltip (translated by the caller). */
  bandLabel: string
  height?: number
  lowerIsBetter?: boolean
}) {
  const rows = data.map((point) => ({
    label: point.label,
    value: point.value,
    band: point.band ?? undefined,
  }))
  const values = data.flatMap((point) => [point.value, ...(point.band ?? [])])
  const min = Math.min(...values)
  const max = Math.max(...values)
  const pad = (max - min || Math.abs(max) || 1) * 0.15
  const best = lowerIsBetter ? min : max

  return (
    <ResponsiveContainer width="100%" height={height}>
      <ComposedChart data={rows} margin={{ top: 8, right: 12, bottom: 4, left: -8 }}>
        <CartesianGrid stroke="hsl(var(--line))" strokeDasharray="2 4" vertical={false} />
        <XAxis
          dataKey="label"
          stroke="hsl(var(--ink-faint))"
          tick={{ fontSize: 10 }}
          tickLine={false}
          axisLine={{ stroke: 'hsl(var(--line))' }}
        />
        <YAxis
          type="number"
          domain={[min - pad, max + pad]}
          stroke="hsl(var(--ink-faint))"
          tick={{ fontSize: 10 }}
          tickLine={false}
          axisLine={false}
          width={52}
          tickFormatter={(value: number) => formatDecimal(value, 3)}
        />
        <Tooltip
          contentStyle={{
            background: 'hsl(var(--surface-raised))',
            border: '1px solid hsl(var(--line))',
            borderRadius: 8,
            fontSize: 12,
          }}
          formatter={(value, name) =>
            Array.isArray(value)
              ? [
                  `${formatDecimal(tooltipNumber(value[0]), 4)} – ${formatDecimal(tooltipNumber(value[1]), 4)}`,
                  tooltipName(name),
                ]
              : [formatDecimal(tooltipNumber(value), 4), tooltipName(name)]
          }
        />
        <ReferenceLine y={best} stroke="hsl(var(--line-strong))" strokeDasharray="4 4" />
        <Area
          dataKey="band"
          name={bandLabel}
          stroke="none"
          fill="hsl(var(--signal))"
          fillOpacity={0.14}
          isAnimationActive={false}
          connectNulls
        />
        <Line
          type="monotone"
          dataKey="value"
          name="puan"
          stroke="hsl(var(--signal))"
          strokeWidth={1.75}
          dot={{ r: 3 }}
          isAnimationActive={false}
        />
      </ComposedChart>
    </ResponsiveContainer>
  )
}
