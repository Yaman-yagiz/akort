import { render, screen } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { describe, expect, it, vi } from 'vitest'
import { ComparisonVerdicts } from './ComparisonVerdicts'
import i18n from '@/i18n'
import type { RunComparison } from '@/lib/types'

function comparison(cells: RunComparison['metrics'][number]['cells']): RunComparison {
  return {
    baseline_job_id: 'a',
    suite_version: 'sv1-abc',
    same_data: true,
    same_split: true,
    runs: [
      {
        job_id: 'a',
        name: 'Kosu A',
        run_id: 'ra',
        content_hash: 'c',
        split_hash: 's',
        is_mock: false,
        evaluation: null,
      },
      {
        job_id: 'b',
        name: 'Kosu B',
        run_id: 'rb',
        content_hash: 'c',
        split_hash: 's',
        is_mock: false,
        evaluation: null,
      },
    ],
    metrics: [{ metric: 'f1_macro', lower_is_better: false, cells }],
    summary: {},
  }
}

const baselineCell = {
  job_id: 'a',
  value: 0.84,
  ci: [0.78, 0.89],
  sample_count: 51,
  verdict: 'baseline' as const,
}

describe('ComparisonVerdicts', () => {
  it('does NOT name a winner when intervals overlap', () => {
    // The phase's acceptance criterion.
    render(
      <ComparisonVerdicts
        data={comparison([
          baselineCell,
          {
            job_id: 'b',
            value: 0.86,
            ci: [0.8, 0.91],
            sample_count: 51,
            verdict: 'indistinguishable',
          },
        ])}
        names={{}}
        onBaselineChange={() => {}}
      />,
    )
    expect(screen.getByText(i18n.t('compare.verdict.indistinguishable'))).toBeInTheDocument()
    expect(screen.queryByText(i18n.t('compare.verdict.better'))).not.toBeInTheDocument()
  })

  it('states the direction for a distinguishable difference', () => {
    render(
      <ComparisonVerdicts
        data={comparison([
          baselineCell,
          {
            job_id: 'b',
            value: 0.95,
            ci: [0.92, 0.97],
            sample_count: 51,
            verdict: 'distinguishable',
            candidate_better: true,
          },
        ])}
        names={{}}
        onBaselineChange={() => {}}
      />,
    )
    expect(screen.getByText(i18n.t('compare.verdict.better'))).toBeInTheDocument()
  })

  it('a not-comparable verdict carries its reason', () => {
    render(
      <ComparisonVerdicts
        data={comparison([
          baselineCell,
          {
            job_id: 'b',
            value: 0.95,
            ci: [0.92, 0.97],
            sample_count: 51,
            verdict: 'not_comparable',
            reason: 'Different suite version: the two numbers were not measured on the same thing.',
          },
        ])}
        names={{}}
        onBaselineChange={() => {}}
      />,
    )
    const badge = screen.getByText(i18n.t('compare.verdict.not_comparable'))
    expect(badge.getAttribute('title')).toContain('Different suite version')
  })

  it('a paired verdict shows the interval of the per-sample difference', () => {
    // The two intervals overlap; the paired interval excludes zero and decides.
    render(
      <ComparisonVerdicts
        data={comparison([
          baselineCell,
          {
            job_id: 'b',
            value: 0.89,
            ci: [0.84, 0.93],
            sample_count: 51,
            verdict: 'distinguishable',
            candidate_better: true,
            difference: 0.05,
            method: 'paired_bootstrap',
            difference_ci: [0.02, 0.08],
            pairs: 51,
          },
        ])}
        names={{}}
        onBaselineChange={() => {}}
      />,
    )
    expect(screen.getByText(i18n.t('compare.verdict.better'))).toBeInTheDocument()
    const line = screen.getByTestId('paired-f1_macro-b')
    expect(line).toHaveTextContent('Δ +0.05')
    expect(line).toHaveTextContent('[+0.02 – +0.08]')
    expect(line.getAttribute('title')).toBe(i18n.t('compare.pairedHint', { count: 51 }))
  })

  it('an overlap verdict says why no paired test was possible', () => {
    render(
      <ComparisonVerdicts
        data={comparison([
          baselineCell,
          {
            job_id: 'b',
            value: 0.86,
            ci: [0.8, 0.91],
            sample_count: 51,
            verdict: 'indistinguishable',
            method: 'interval_overlap',
            paired_unavailable: 'no_sample_ids',
          },
        ])}
        names={{}}
        onBaselineChange={() => {}}
      />,
    )
    const badge = screen.getByText(i18n.t('compare.verdict.indistinguishable'))
    expect(badge.getAttribute('title')).toBe(i18n.t('compare.pairedUnavailable.no_sample_ids'))
    expect(screen.queryByTestId('paired-f1_macro-b')).toBeNull()
  })

  it('a run can be chosen to change the reference', async () => {
    const onBaselineChange = vi.fn()
    render(
      <ComparisonVerdicts
        data={comparison([
          baselineCell,
          {
            job_id: 'b',
            value: 0.86,
            ci: [0.8, 0.91],
            sample_count: 51,
            verdict: 'indistinguishable',
          },
        ])}
        names={{}}
        onBaselineChange={onBaselineChange}
      />,
    )
    await userEvent.click(screen.getByRole('button', { name: i18n.t('compare.makeBaseline') }))
    expect(onBaselineChange).toHaveBeenCalledWith('b')
  })

  it('shows a different split with a badge', () => {
    const data = comparison([baselineCell])
    render(
      <ComparisonVerdicts
        data={{ ...data, same_split: false }}
        names={{}}
        onBaselineChange={() => {}}
      />,
    )
    expect(screen.getByTestId('same-split')).toHaveTextContent(i18n.t('compare.differentSplit'))
  })
})
