import { render, screen, within } from '@testing-library/react'
import { afterEach, describe, expect, it } from 'vitest'
import { RunMetricPanels } from './RunMetricPanels'
import { isUnitIntervalSeries, planRunCharts } from './runCharts'
import {
  formatAxisNumber,
  formatMetricNumber,
  type ChartSeries,
} from '@/components/charts/MetricChart'
import i18n from '@/i18n'
import { groupMetricKeys } from '@/lib/metrics'

const series = (key: string, values: number[]): ChartSeries => ({
  key,
  label: key,
  points: values.map((value, index) => ({ step: (index + 1) * 10, value })),
})

/** Real keys of a completed HF run (live run, BUG-ui-10). */
const RUN = [
  series('eval/f1_macro', [0.5, 0.7, 0.81]),
  series('eval/accuracy', [0.6, 0.7, 0.8]),
  series('eval/precision_macro', [0.55, 0.72, 0.79]),
  series('eval/perplexity', [12.5, 8.1, 6.3]),
  series('eval/loss', [1.2, 0.8, 0.4]),
  series('train/loss', [1.4, 0.9, 0.5]),
  series('train/total_flos', [4.1e14, 8.2e14, 1.2e15]),
  series('train/train_runtime', [30, 60, 91]),
  series('train/train_samples_per_second', [29.1, 29.3, 29.4]),
  series('train/learning_rate', [5e-5, 3e-5, 1e-5]),
  series('train/grad_norm', [3.2, 2.1, 1.9]),
  series('train/epoch', [1, 2, 3]),
  series('eval/runtime', [0.5, 0.5, 0.49]),
]

const keysOf = (charts: ChartSeries[][]) => charts.map((chart) => chart.map((item) => item.key))

describe('run charts: which series goes on which chart', () => {
  it('system/counter metrics are separated by groupMetricKeys', () => {
    const groups = groupMetricKeys(RUN.map((item) => item.key))
    expect(groups.system.sort()).toEqual(
      [
        'train/total_flos',
        'train/train_runtime',
        'train/train_samples_per_second',
        'train/learning_rate',
        'train/grad_norm',
        'train/epoch',
        'eval/runtime',
      ].sort(),
    )
    expect(groups.evaluation).not.toContain('train/total_flos')
  })

  it('the loss family on one chart, 0..1 evaluation on one chart, counters separate', () => {
    const plan = planRunCharts(RUN, 'eval/f1_macro')
    expect(plan.primary?.key).toBe('eval/f1_macro')
    expect(plan.loss.map((item) => item.key)).toEqual(['eval/loss', 'train/loss'])
    // Ratios together; perplexity (outside 0..1) in its own chart.
    expect(keysOf(plan.charts.evaluation)).toEqual([
      ['eval/accuracy', 'eval/precision_macro'],
      ['eval/perplexity'],
    ])
    // Each system metric ALONE: total_flos shares an axis with no series.
    for (const chart of plan.charts.system) expect(chart).toHaveLength(1)
    const allCharts = [
      ...plan.charts.evaluation,
      ...plan.charts.training,
      ...plan.charts.system,
      plan.loss,
    ]
    const withFlos = allCharts.find((chart) =>
      chart.some((item) => item.key === 'train/total_flos'),
    )
    expect(withFlos).toHaveLength(1)
  })

  it('if the primary metric is a loss the loss family joins its chart', () => {
    const plan = planRunCharts(RUN, 'eval/loss')
    expect(plan.primary?.key).toBe('eval/loss')
    expect(plan.primaryWithLoss).toBe(true)
    expect(plan.loss.map((item) => item.key)).toEqual(['train/loss'])
  })

  it('a single point outside 0..1 moves the series off the ratio chart', () => {
    expect(isUnitIntervalSeries(series('eval/f1', [0, 0.5, 1]))).toBe(true)
    expect(isUnitIntervalSeries(series('eval/mae', [0.2, 1.4]))).toBe(false)
    expect(isUnitIntervalSeries(series('eval/x', []))).toBe(false)
  })

  it('quality series in the training group (DPO rewards) each on its own chart', () => {
    const plan = planRunCharts(
      [
        ...RUN,
        series('train/rewards_chosen', [0.1, 0.4, 0.9]),
        series('train/rewards_margin', [0.0, 1.5, 3.2]),
      ],
      'eval/f1_macro',
    )
    expect(keysOf(plan.charts.training)).toEqual([
      ['train/rewards_chosen'],
      ['train/rewards_margin'],
    ])
  })
})

describe('axis labels', () => {
  afterEach(async () => {
    await i18n.changeLanguage('en')
  })

  it('large numbers are abbreviated, not truncated', async () => {
    await i18n.changeLanguage('en')
    expect(formatAxisNumber(1.2e15)).toBe('1.2e15')
    expect(formatAxisNumber(4e-5)).toBe('4e-5')
    expect(formatAxisNumber(0.8123)).toBe('0.812')
    expect(formatAxisNumber(0)).toBe('0')
    await i18n.changeLanguage('tr')
    expect(formatAxisNumber(1.2e15)).toBe('1,2e15')
    // No label is longer than 7 characters (axis is 56 px).
    for (const value of [1.2e15, 8.2e14, 123456, 99999, 1234.5, 0.00012]) {
      expect(formatAxisNumber(value).length).toBeLessThanOrEqual(7)
    }
    expect(formatMetricNumber(1.23456e15)).toBe('1,235e15')
  })

  it('scientific notation also for a single-point counter metric', () => {
    render(
      <RunMetricPanels
        series={[
          series('eval/f1_macro', [0.5, 0.8]),
          {
            key: 'train/total_flos',
            label: 'train/total_flos',
            points: [{ step: 5, value: 1.2e15 }],
          },
        ]}
        primary={{ key: 'eval/f1_macro', value: 0.8, lower_is_better: false }}
        xLabel="step"
      />,
    )
    const system = screen.getByTestId('metric-group-system')
    expect(within(system).getByText(/1\.2e15/)).toBeInTheDocument()
    expect(system.textContent).not.toContain('000.000')
  })
})

describe('RunMetricPanels', () => {
  it('ratios on one wide chart, counters on separate small charts', () => {
    render(
      <RunMetricPanels
        series={RUN}
        primary={{ key: 'eval/f1_macro', value: 0.81, lower_is_better: false }}
        xLabel="step"
      />,
    )
    const evaluation = screen.getByTestId('metric-group-evaluation')
    const charts = within(evaluation).getAllByTestId('metric-chart')
    expect(charts.map((chart) => chart.dataset.series)).toEqual([
      'eval/accuracy,eval/precision_macro',
      'eval/perplexity',
    ])
    const system = screen.getByTestId('metric-group-system')
    const systemCharts = within(system).getAllByTestId('metric-chart')
    expect(systemCharts.every((chart) => !chart.dataset.series?.includes(','))).toBe(true)
  })
})
