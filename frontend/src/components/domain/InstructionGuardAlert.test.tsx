import { screen } from '@testing-library/react'
import { describe, expect, it } from 'vitest'
import i18n from '@/i18n'
import { renderWithProviders } from '@/test/utils'
import { findRawKeys } from '@/test/rawKeys'
import { guidePath } from '@/lib/guideSections'
import { GUARD_METRIC, PROBE_COUNT } from '@/lib/instructionGuard'
import { InstructionGuardAlert } from './InstructionGuardAlert'

const t = (key: string, options?: Record<string, unknown>) => i18n.t(key, options)
const series = (...passed: Array<[number, number]>) => [
  {
    key: GUARD_METRIC,
    label: GUARD_METRIC,
    points: passed.map(([step, value]) => ({ step, value: value / PROBE_COUNT })),
  },
]

describe('Instruction-following guard alert', () => {
  it('if the guard stopped training it states the step and the restored checkpoint', () => {
    renderWithProviders(
      <InstructionGuardAlert
        series={series([0, 5], [500, 4], [1000, 2])}
        config={{ instruction_guard: 'stop', instruction_guard_max_drop: 2 }}
      />,
    )
    expect(screen.getByText(t('training.instructionGuard.stoppedTitle'))).toBeInTheDocument()
    expect(
      screen.getByText(
        t('training.instructionGuard.body', {
          step: 1000,
          latest: 2,
          baseline: 5,
          total: 12,
          floor: 3,
        }),
      ),
    ).toBeInTheDocument()
    expect(
      screen.getByText(t('training.instructionGuard.restored', { step: 500 })),
    ).toBeInTheDocument()
    expect(screen.getByRole('link')).toHaveAttribute(
      'href',
      guidePath('instructionGuard', i18n.language),
    )
    expect(findRawKeys(document.body)).toEqual([])
  })

  it('if it only measures it states the drop and the remedy', () => {
    renderWithProviders(
      <InstructionGuardAlert
        series={series([0, 5], [500, 0])}
        config={{ instruction_guard: 'measure' }}
      />,
    )
    expect(screen.getByText(t('training.instructionGuard.droppedTitle'))).toBeInTheDocument()
    expect(screen.getByText(t('training.instructionGuard.advice'))).toBeInTheDocument()
  })

  it('hidden when the guard is off or there is no drop', () => {
    const { container } = renderWithProviders(
      <InstructionGuardAlert
        series={series([0, 5], [500, 5])}
        config={{ instruction_guard: 'stop' }}
      />,
    )
    expect(container).toBeEmptyDOMElement()
  })
})
