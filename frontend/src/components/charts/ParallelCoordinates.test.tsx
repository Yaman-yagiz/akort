import { fireEvent, render, screen } from '@testing-library/react'
import { describe, expect, it } from 'vitest'
import { ParallelCoordinates } from './ParallelCoordinates'
import type { SweepTrial } from '@/lib/types'

function trial(
  id: string,
  lr: number,
  r: number,
  value: number | null,
  rank: number | null,
): SweepTrial {
  return {
    job_id: id,
    name: `deneme-${id}`,
    status: value === null ? 'failed' : 'completed',
    config: { learning_rate: lr, lora_r: r },
    metric_value: value,
    duration_seconds: 10,
    error_code: null,
    rank,
  }
}

const LABELS = { best: 'En iyi', unscored: 'sonuc yok', worse: 'kotu', better: 'iyi' }

describe('ParallelCoordinates', () => {
  it('draws one line per trial and labels the best one directly', () => {
    render(
      <ParallelCoordinates
        trials={[
          trial('a', 1e-5, 8, 0.7, 2),
          trial('b', 1e-4, 16, 0.9, 1),
          trial('c', 1e-3, 8, null, null),
        ]}
        metricKey="eval/f1_macro"
        lowerIsBetter={false}
        labels={LABELS}
      />,
    )
    for (const id of ['a', 'b', 'c'])
      expect(screen.getByTestId(`pc-line-${id}`)).toBeInTheDocument()
    expect(screen.getByText('En iyi: deneme-b')).toBeInTheDocument()
  })

  it('a trial without the metric is drawn dashed and neutral', () => {
    render(
      <ParallelCoordinates
        trials={[trial('a', 1e-5, 8, 0.7, 1), trial('c', 1e-3, 16, null, null)]}
        metricKey="eval/f1_macro"
        lowerIsBetter={false}
        labels={LABELS}
      />,
    )
    const visible = screen.getByTestId('pc-line-c').querySelectorAll('polyline')[1]!
    expect(visible.getAttribute('stroke-dasharray')).toBe('4 3')
    expect(visible.getAttribute('stroke')).toBe('hsl(var(--ink-faint))')
  })

  it('shows the value of the hovered trial', () => {
    render(
      <ParallelCoordinates
        trials={[trial('a', 1e-5, 8, 0.7, 2), trial('b', 1e-4, 16, 0.9, 1)]}
        metricKey="eval/f1_macro"
        lowerIsBetter={false}
        labels={LABELS}
      />,
    )
    fireEvent.mouseEnter(screen.getByTestId('pc-line-a'))
    expect(screen.getByTestId('pc-tooltip')).toHaveTextContent('deneme-a')
  })

  it('a hyperparameter that does not vary gets no axis', () => {
    const { container } = render(
      <ParallelCoordinates
        trials={[trial('a', 1e-5, 8, 0.7, 2), trial('b', 1e-4, 8, 0.9, 1)]}
        metricKey="eval/f1_macro"
        lowerIsBetter={false}
        labels={LABELS}
      />,
    )
    expect(container.textContent).toContain('learning_rate')
    expect(container.textContent).not.toContain('lora_r')
  })
})
