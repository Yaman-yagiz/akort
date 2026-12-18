import { screen } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { useState } from 'react'
import { afterEach, describe, expect, it, vi } from 'vitest'
import { BaseModelPicker } from './BaseModelPicker'
import { page, stubApi, type RecordedCall } from '@/components/domain/lifecycle.testing'
import i18n from '@/i18n'
import type { FormTemplate } from '@/lib/trainingForm'
import { renderWithProviders } from '@/test/utils'

const t = (key: string, options?: Record<string, unknown>) => i18n.t(key, options)

const TEMPLATE = {
  key: 'text-classification',
  modality: 'text',
  task_type: 'text-classification',
  accepted_formats: ['text-classification'],
  requires_base_model: true,
  config_schema: { properties: {} },
} as unknown as FormTemplate

const MODEL = {
  id: 'bm-1',
  display_name: 'BERTurk Base',
  param_count: 110_000_000,
  source: 'hf',
  modality: 'text',
  is_verified: true,
  is_verified_on_this_gpu: false,
  verified_gpu_model: 'RTX 3060',
}

/** No verified model on this machine; the task list has one model. */
function mount(initial: string) {
  const api = stubApi({
    '/v1/base-models': (call: RecordedCall) =>
      call.query.get('verified_only') === 'true' ? page([]) : page([MODEL]),
    '/v1/hardware/detected': { name: 'RTX 4060 Laptop', backend: 'cuda' },
  })
  function Harness() {
    const [value, setValue] = useState(initial)
    return (
      <>
        <BaseModelPicker template={TEMPLATE} value={value} onChange={setValue} />
        <output data-testid="value">{value}</output>
      </>
    )
  }
  renderWithProviders(<Harness />)
  return api
}

describe('BaseModelPicker: verified filter', () => {
  afterEach(() => vi.unstubAllGlobals())

  it('with no verified model the list falls back to all; when the filter is on the reason and a turn-off button appear', async () => {
    mount('bm-1')
    // Default: no verified model, the filter is off and the reason is shown.
    expect(
      await screen.findByText(
        t('trainingForm.model.fallbackAll', { machine: 'RTX 4060 Laptop', gpus: 'RTX 3060' }),
      ),
    ).toBeInTheDocument()
    const filter = screen.getByRole('switch', { name: t('trainingForm.model.verifiedOnly') })
    expect(filter).toHaveAttribute('aria-checked', 'false')
    expect(
      screen.getByRole('button', { name: new RegExp(`^${t('training.baseModel')}`) }),
    ).toHaveTextContent('BERTurk Base')

    // Turning the filter on drops a selection outside the list; the empty list is explained.
    await userEvent.click(filter)
    expect(filter).toHaveAttribute('aria-checked', 'true')
    expect(screen.getByTestId('value')).toBeEmptyDOMElement()
    expect(
      screen.getByText(t('trainingForm.model.noneVerified', { machine: 'RTX 4060 Laptop' })),
    ).toBeInTheDocument()

    await userEvent.click(
      screen.getByRole('button', { name: t('trainingForm.model.turnOffFilter') }),
    )
    expect(filter).toHaveAttribute('aria-checked', 'false')

    // A model is selected.
    await userEvent.click(
      screen.getByRole('button', { name: new RegExp(`^${t('training.baseModel')}`) }),
    )
    await userEvent.click(
      await screen.findByRole('option', { name: (name) => name.startsWith('BERTurk Base') }),
    )
    expect(screen.getByTestId('value')).toHaveTextContent('bm-1')
  })
})
