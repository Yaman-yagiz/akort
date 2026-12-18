import { render, screen, within } from '@testing-library/react'
import { describe, expect, it } from 'vitest'
import i18n from '@/i18n'
import { PromoteComparisonTable, type GateComparison } from './PromoteComparisonTable'

const t = (key: string, options?: Record<string, unknown>) => i18n.t(key, options)

/** The `comparison` block of the `registry.evaluate_promote_gate` output. */
const BASE: GateComparison = {
  primary_metric: 'f1_macro',
  candidate: 0.84,
  incumbent: 0.8,
  incumbent_version_no: 1,
  is_better: true,
  delta: 0.04,
  latency: { measured: false },
  significance: {
    sample_count: 51,
    underpowered: true,
    minimum_detectable_difference: 0.12,
    below_detectable: true,
    candidate_interval: [0.78, 0.9],
    incumbent_interval: [0.74, 0.86],
    intervals_overlap: true,
  },
}

describe('Promotion comparison table', () => {
  it('metric, candidate, live and difference columns instead of JSON', () => {
    render(<PromoteComparisonTable comparison={BASE} />)
    const table = screen.getByRole('table')
    expect(
      within(table).getByText(t('flows.promote.incumbentVersion', { version: 1 })),
    ).toBeInTheDocument()
    const row = within(table).getByRole('row', { name: /f1_macro/ })
    expect(row).toHaveTextContent('0.84')
    expect(row).toHaveTextContent('0.80')
    expect(row).toHaveTextContent('+0.04')
    expect(screen.queryByText(/"primary_metric"/)).toBeNull()
  })

  it('does not say "better" when the intervals overlap: at noise level', () => {
    render(<PromoteComparisonTable comparison={BASE} />)
    expect(screen.getByText(t('flows.promote.noise'))).toBeInTheDocument()
    expect(screen.queryByText(t('flows.promote.better'))).toBeNull()
    expect(screen.getByText(t('flows.promote.overlap'))).toBeInTheDocument()
    expect(screen.getByText(t('flows.promote.underpowered'))).toBeInTheDocument()
  })

  it('gives a verdict when there is no overlap; unmeasured latency says "not measured"', () => {
    render(
      <PromoteComparisonTable
        comparison={{
          ...BASE,
          significance: { ...BASE.significance, below_detectable: false, intervals_overlap: false },
        }}
      />,
    )
    expect(screen.getByText(t('flows.promote.better'))).toBeInTheDocument()
    expect(
      screen.getByRole('row', { name: new RegExp(t('flows.promote.latency.title')) }),
    ).toHaveTextContent(t('runDetail.notMeasured'))
  })

  it('measured latency row by row', () => {
    render(
      <PromoteComparisonTable
        comparison={{
          ...BASE,
          latency: {
            measured: true,
            p50_ms: { candidate: 12, incumbent: 10, delta: 2, relative: 0.2 },
          },
        }}
      />,
    )
    const row = screen.getByRole('row', {
      name: new RegExp(t('flows.promote.latency.p50_ms').replace(/[()]/g, '.')),
    })
    expect(row).toHaveTextContent('+2.0')
  })

  it('the paired difference decides even when the intervals overlap', () => {
    // Overlapping intervals and below the (unpaired) detectable difference, yet the
    // per-sample difference over the same gold set excludes zero.
    render(
      <PromoteComparisonTable
        comparison={{
          ...BASE,
          significance: {
            ...BASE.significance,
            paired: { difference: 0.04, ci: [0.015, 0.065], pairs: 51, distinguishable: true },
            noise: false,
          },
        }}
      />,
    )
    expect(screen.getByText(t('flows.promote.better'))).toBeInTheDocument()
    expect(screen.queryByText(t('flows.promote.noise'))).toBeNull()
    const row = screen.getByTestId('promote-paired')
    expect(row).toHaveTextContent('0.015 – 0.065')
    expect(row).toHaveTextContent(t('flows.promote.pairedExcludesZero', { count: 51 }))
  })

  it('a paired interval holding zero is noise', () => {
    render(
      <PromoteComparisonTable
        comparison={{
          ...BASE,
          significance: {
            ...BASE.significance,
            below_detectable: false,
            intervals_overlap: false,
            paired: { difference: 0.04, ci: [-0.01, 0.09], pairs: 51, distinguishable: false },
            noise: true,
          },
        }}
      />,
    )
    expect(screen.getByText(t('flows.promote.noise'))).toBeInTheDocument()
    expect(screen.getByTestId('promote-paired')).toHaveTextContent(
      t('flows.promote.pairedIncludesZero', { count: 51 }),
    )
  })

  it('draws nothing without a primary metric', () => {
    const { container } = render(<PromoteComparisonTable comparison={{}} />)
    expect(container).toBeEmptyDOMElement()
  })
})
