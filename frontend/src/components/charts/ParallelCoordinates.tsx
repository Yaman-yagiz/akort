import { useMemo, useState } from 'react'
import { formatDecimal } from '@/lib/format'
import type { SweepTrial } from '@/lib/types'

interface Axis {
  key: string
  label: string
  kind: 'numeric' | 'log' | 'categorical'
  categories: string[]
  min: number
  max: number
}

const WIDTH = 720
const HEIGHT = 260
const PAD_X = 48
const PAD_TOP = 28
const PAD_BOTTOM = 26

function numeric(value: unknown): number | null {
  return typeof value === 'number' && Number.isFinite(value) ? value : null
}

/** Denemeler arasinda DEGISEN hiperparametreler; sabit olan eksen bilgi tasimaz. */
function buildAxes(trials: SweepTrial[], metricKey: string): Axis[] {
  const keys = new Set<string>()
  trials.forEach((trial) => Object.keys(trial.config ?? {}).forEach((key) => keys.add(key)))
  const axes: Axis[] = []
  for (const key of [...keys].sort()) {
    const values = trials.map((trial) => trial.config?.[key])
    const distinct = new Set(values.map((value) => JSON.stringify(value)))
    if (distinct.size < 2) continue
    const numbers = values.map(numeric)
    if (numbers.every((value) => value !== null)) {
      const list = numbers as number[]
      const min = Math.min(...list)
      const max = Math.max(...list)
      // On kattan genis ve pozitif aralik (ogrenme orani gibi) log eksende
      // okunur; dogrusal eksende kucuk degerler tek noktaya yigilir.
      const log = min > 0 && max / min >= 10
      axes.push({ key, label: key, kind: log ? 'log' : 'numeric', categories: [], min, max })
    } else {
      const categories = [...distinct].map((value) => JSON.parse(value) as unknown).map(String)
      axes.push({ key, label: key, kind: 'categorical', categories, min: 0, max: 1 })
    }
  }
  const scores = trials.map((trial) => trial.metric_value).filter((v): v is number => v !== null)
  if (scores.length > 0) {
    axes.push({
      key: '__metric__',
      label: metricKey,
      kind: 'numeric',
      categories: [],
      min: Math.min(...scores),
      max: Math.max(...scores),
    })
  }
  return axes
}

function position(axis: Axis, value: unknown): number | null {
  if (axis.kind === 'categorical') {
    const index = axis.categories.indexOf(String(value))
    if (index < 0) return null
    return axis.categories.length === 1 ? 0.5 : index / (axis.categories.length - 1)
  }
  const number = numeric(value)
  if (number === null) return null
  if (axis.max === axis.min) return 0.5
  if (axis.kind === 'log') {
    return (
      (Math.log10(number) - Math.log10(axis.min)) / (Math.log10(axis.max) - Math.log10(axis.min))
    )
  }
  return (number - axis.min) / (axis.max - axis.min)
}

/**
 * Paralel koordinat: hangi hiperparametrenin sonucu belirledigi tek bakista.
 *
 * Renk metrigin BUYUKLUGUNU tasir (tek ton, sirali): daha iyi deneme daha
 * yogun. Metrigi olmayan denemeler notr ve kesikli cizilir - "kotu sonuc"
 * ile "sonuc yok" ayni sey degildir. Ayni bilgi liderlik tablosunda sayi
 * olarak durur (tablo gorunumu).
 */
export function ParallelCoordinates({
  trials,
  metricKey,
  lowerIsBetter,
  labels,
}: {
  trials: SweepTrial[]
  metricKey: string
  lowerIsBetter: boolean
  labels: { best: string; unscored: string; worse: string; better: string }
}) {
  const [hovered, setHovered] = useState<string | null>(null)
  const axes = useMemo(() => buildAxes(trials, metricKey), [trials, metricKey])
  if (axes.length < 2) return null

  const metricAxis = axes.find((axis) => axis.key === '__metric__')
  const plotWidth = WIDTH - PAD_X * 2
  const x = (index: number) =>
    PAD_X + (axes.length === 1 ? 0 : (index / (axes.length - 1)) * plotWidth)
  const y = (fraction: number) => PAD_TOP + (1 - fraction) * (HEIGHT - PAD_TOP - PAD_BOTTOM)

  function quality(trial: SweepTrial): number | null {
    if (trial.metric_value === null || !metricAxis) return null
    const fraction = position(metricAxis, trial.metric_value) ?? 0.5
    return lowerIsBetter ? 1 - fraction : fraction
  }

  const best = trials.find((trial) => trial.rank === 1)
  const ordered = [...trials].sort((a, b) => (quality(a) ?? -1) - (quality(b) ?? -1))
  const hoveredTrial = trials.find((trial) => trial.job_id === hovered)

  return (
    <div className="space-y-2">
      <svg
        viewBox={`0 0 ${WIDTH} ${HEIGHT}`}
        className="w-full"
        role="img"
        aria-label={`parallel coordinates: ${metricKey}`}
      >
        {axes.map((axis, index) => (
          <g key={axis.key}>
            <line
              x1={x(index)}
              x2={x(index)}
              y1={y(0)}
              y2={y(1)}
              stroke="hsl(var(--line-strong))"
              strokeWidth={1}
            />
            {/* Kenar eksenlerin basligi ortalanirsa cizim alaninin disina
                tasip kesiliyordu ("earning_rate"); kenara yaslanir. */}
            <text
              x={index === 0 ? 2 : index === axes.length - 1 ? WIDTH - 2 : x(index)}
              y={14}
              textAnchor={index === 0 ? 'start' : index === axes.length - 1 ? 'end' : 'middle'}
              className="fill-ink-muted font-mono"
              fontSize={10}
            >
              {axis.kind === 'log' ? `${axis.label} · log` : axis.label}
            </text>
            {axis.kind === 'categorical' ? (
              axis.categories.map((category, position_) => (
                <text
                  key={category}
                  x={x(index) + 4}
                  y={
                    y(
                      axis.categories.length === 1 ? 0.5 : position_ / (axis.categories.length - 1),
                    ) + 3
                  }
                  className="fill-ink-faint font-mono"
                  fontSize={9}
                >
                  {category}
                </text>
              ))
            ) : (
              <>
                {/* Uc degerlerdeki denemeler eksenin ucundan gecer; etiket
                    cizginin ustune binmesin diye ilk eksende sola, son
                    eksende saga yazilir, aradakilerde zemin rengiyle cevrelenir. */}
                {[
                  { value: axis.max, at: y(1) + 3 },
                  { value: axis.min, at: y(0) + 3 },
                ].map((tick) => (
                  <text
                    key={tick.at}
                    x={index === 0 ? x(index) - 6 : x(index) + 6}
                    y={tick.at}
                    textAnchor={index === 0 ? 'end' : 'start'}
                    className="fill-ink-faint font-mono"
                    stroke="hsl(var(--surface))"
                    strokeWidth={3}
                    paintOrder="stroke"
                    fontSize={9}
                  >
                    {formatDecimal(tick.value, 4)}
                  </text>
                ))}
              </>
            )}
          </g>
        ))}

        {ordered.map((trial) => {
          const points = axes
            .map((axis, index) => {
              const value =
                axis.key === '__metric__' ? trial.metric_value : trial.config?.[axis.key]
              const fraction = position(axis, value)
              return fraction === null ? null : `${x(index)},${y(fraction)}`
            })
            .filter(Boolean)
            .join(' ')
          const score = quality(trial)
          const isHovered = hovered === trial.job_id
          const dimmed = hovered !== null && !isHovered
          const stroke =
            score === null
              ? 'hsl(var(--ink-faint))'
              : `color-mix(in oklab, hsl(var(--seq-high)) ${Math.round(score * 100)}%, hsl(var(--seq-low)))`
          return (
            <g
              key={trial.job_id}
              onMouseEnter={() => setHovered(trial.job_id)}
              onMouseLeave={() => setHovered(null)}
              data-testid={`pc-line-${trial.job_id}`}
            >
              {/* Genis gorunmez hedef: 2px cizgiyi farenin yakalamasi zor. */}
              <polyline points={points} fill="none" stroke="transparent" strokeWidth={10} />
              <polyline
                points={points}
                fill="none"
                stroke={stroke}
                strokeWidth={isHovered ? 3 : 2}
                strokeDasharray={score === null ? '4 3' : undefined}
                strokeLinejoin="round"
                opacity={dimmed ? 0.25 : 1}
              />
            </g>
          )
        })}

        {best && metricAxis && best.metric_value !== null && (
          <BestLabel
            x={x(axes.length - 1) - 6}
            fraction={position(metricAxis, best.metric_value) ?? 0.5}
            y={y}
            text={`${labels.best}: ${best.name}`}
          />
        )}
      </svg>

      <div className="flex flex-wrap items-center gap-4 text-2xs text-ink-muted">
        <span className="flex items-center gap-1.5">
          {labels.worse}
          <span
            className="h-2 w-24 rounded-xs"
            style={{
              background: 'linear-gradient(90deg, hsl(var(--seq-low)), hsl(var(--seq-high)))',
            }}
          />
          {labels.better}
        </span>
        <span className="flex items-center gap-1.5">
          <svg width="24" height="6" aria-hidden>
            <line
              x1="0"
              x2="24"
              y1="3"
              y2="3"
              stroke="hsl(var(--ink-faint))"
              strokeWidth="2"
              strokeDasharray="4 3"
            />
          </svg>
          {labels.unscored}
        </span>
        {hoveredTrial && (
          <span className="font-mono text-ink" data-testid="pc-tooltip">
            {hoveredTrial.name} · {metricKey}={' '}
            {hoveredTrial.metric_value === null ? '—' : formatDecimal(hoveredTrial.metric_value, 5)}
          </span>
        )}
      </div>
    </div>
  )
}

/**
 * En iyi denemenin etiketi. Kazanan cogu zaman eksenin tepesindedir; etiket
 * cizginin ustune yazilirsa eksen basligiyla cakisiyordu. Tepeye yakinsa
 * cizginin ALTINA yazilir.
 */
function BestLabel({
  x,
  fraction,
  y,
  text,
}: {
  x: number
  fraction: number
  y: (fraction: number) => number
  text: string
}) {
  const below = fraction > 0.85
  return (
    <text
      x={x}
      y={below ? y(fraction) + 14 : y(fraction) - 6}
      textAnchor="end"
      className="fill-ink"
      stroke="hsl(var(--surface))"
      strokeWidth={3}
      paintOrder="stroke"
      fontSize={10}
    >
      {text}
    </text>
  )
}
