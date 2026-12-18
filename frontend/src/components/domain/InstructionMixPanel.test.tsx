import { screen, waitFor } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { afterEach, describe, expect, it, vi } from 'vitest'
import i18n from '@/i18n'
import { page, stubApi } from '@/components/domain/lifecycle.testing'
import { renderWithProviders } from '@/test/utils'
import { MIX_RATIO_FIELD, MIX_VERSION_FIELD, mixCount, roundHalfEven } from '@/lib/instructionMix'
import { InstructionMixPanel } from './InstructionMixPanel'

const t = (key: string, options?: Record<string, unknown>) => i18n.t(key, options)

function detail(id: string, train: number) {
  return {
    id,
    dataset_id: 'x',
    version_no: 1,
    status: 'ready',
    row_count: Math.round(train / 0.8),
    stats_json: { split: { counts: { train, validation: 10, test: 10 } } },
  }
}

describe('Instruction-retention mix', () => {
  afterEach(() => vi.unstubAllGlobals())

  it('the row count is computed by the same rule as the training script (halves to even)', () => {
    expect(roundHalfEven(2.5)).toBe(2)
    expect(roundHalfEven(3.5)).toBe(4)
    expect(roundHalfEven(2.4)).toBe(2)
    // 11,143 domain samples, 15% share: round(11143 * 0.15 / 0.85) = 1966
    expect(mixCount(11143, 0.15, 50_000)).toBe(1966)
    expect(mixCount(100, 0.5, 30)).toBe(30)
    expect(mixCount(0, 0.2, 10)).toBe(0)
  })

  it('only chat-format datasets are offered; the chosen version and the summary', async () => {
    stubApi({
      '/v1/datasets': page([
        { id: 'ds-genel', name: 'genel-talimatlar', dataset_format: 'messages' },
        { id: 'ds-sinif', name: 'duygu', dataset_format: 'text-classification' },
        { id: 'ds-hukuk', name: 'hukuk', dataset_format: 'instruction' },
      ]),
      '/v1/datasets/ds-genel/versions': [
        { id: 'v-genel', version_no: 1, status: 'ready', row_count: 5000 },
        { id: 'v-taslak', version_no: 2, status: 'draft', row_count: 10 },
      ],
      '/v1/dataset-versions/v-hukuk': detail('v-hukuk', 11143),
      '/v1/dataset-versions/v-genel': detail('v-genel', 4000),
    })
    const onChange = vi.fn()
    const { rerender } = renderWithProviders(
      <InstructionMixPanel
        projectId="p-1"
        mainVersionId="v-hukuk"
        values={{ [MIX_RATIO_FIELD]: 0.15 }}
        onChange={onChange}
      />,
    )
    await userEvent.click(
      await screen.findByRole('button', { name: t('trainingForm.instructionMix.dataset') }),
    )
    expect(screen.queryByRole('option', { name: /duygu/ })).toBeNull()
    await userEvent.click(await screen.findByRole('option', { name: /genel-talimatlar/ }))
    await userEvent.click(
      screen.getByRole('button', { name: t('trainingForm.instructionMix.version') }),
    )
    // An unverified version is not offered.
    expect(screen.queryByRole('option', { name: /^v2/ })).toBeNull()
    await userEvent.click(await screen.findByRole('option', { name: /^v1/ }))
    expect(onChange).toHaveBeenLastCalledWith(MIX_VERSION_FIELD, 'v-genel')

    rerender(
      <InstructionMixPanel
        projectId="p-1"
        mainVersionId="v-hukuk"
        values={{ [MIX_RATIO_FIELD]: 0.15, [MIX_VERSION_FIELD]: 'v-genel' }}
        onChange={onChange}
      />,
    )
    await waitFor(() =>
      expect(screen.getByTestId('instruction-mix-count')).toHaveTextContent('1,966'),
    )
    expect(screen.getByTestId('instruction-mix-count')).toHaveTextContent('11,143')
  })

  it('the mix share changes step by step and without noise with increase/decrease', async () => {
    stubApi({ '/v1/datasets': page([]) })
    const onChange = vi.fn()
    renderWithProviders(
      <InstructionMixPanel
        projectId="p-1"
        mainVersionId=""
        values={{ [MIX_RATIO_FIELD]: 0.35 }}
        onChange={onChange}
      />,
    )
    const ratio = await screen.findByRole('spinbutton', {
      name: t('trainingForm.instructionMix.ratio'),
    })
    expect(ratio).toHaveValue(0.35)
    await userEvent.click(screen.getByRole('button', { name: t('app.increase') }))
    expect(onChange).toHaveBeenLastCalledWith(MIX_RATIO_FIELD, 0.4)
    await userEvent.click(screen.getByRole('button', { name: t('app.decrease') }))
    expect(onChange).toHaveBeenLastCalledWith(MIX_RATIO_FIELD, 0.3)
  })
})
