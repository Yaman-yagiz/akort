import { screen, within } from '@testing-library/react'
import { describe, expect, it } from 'vitest'
import i18n from '@/i18n'
import { renderWithProviders } from '@/test/utils'
import { GgufQualityTable } from './GgufQualityTable'

const t = (key: string, options?: Record<string, unknown>) => i18n.t(key, options)

describe('GGUF quality table', () => {
  it('sorts types from largest to smallest and shows no KLD on the reference', () => {
    renderWithProviders(
      <GgufQualityTable
        quality={{
          reference: { type: 'BF16', ppl: 6.234 },
          evaluation: {
            dataset_version_id: 'v',
            text_field: 'text',
            split: 'test',
            rows: 120,
            chars: 1000,
            sha256: 'b'.repeat(64),
            chunks: 40,
            context: 512,
          },
          imatrix: null,
          quantizations: {
            Q4_K_M: { size_bytes: 5_500_000_000, kld_mean: 0.033478, same_top_p: 93.479 },
            BF16: { size_bytes: 18_000_000_000 },
            IQ2_S: { size_bytes: 3_000_000_000, kld_mean: 0.41, same_top_p: 71.2 },
          },
        }}
      />,
    )
    const rows = screen.getAllByRole('row').slice(1)
    expect(rows.map((row) => within(row).getAllByRole('cell')[0].textContent)).toEqual([
      'BF16',
      'Q4_K_M',
      'IQ2_S',
    ])
    expect(within(rows[0]).getAllByRole('cell')[2].textContent).toBe('—')
    expect(screen.getByText(/0[.,]0335/)).toBeInTheDocument()
    expect(screen.queryByText(t('exports.quality.notMeasured'))).not.toBeInTheDocument()
  })

  it('says so when no measurement was requested', () => {
    renderWithProviders(
      <GgufQualityTable quality={{ quantizations: { Q4_K_M: { size_bytes: 10 } } }} />,
    )
    expect(screen.getByText(t('exports.quality.notMeasured'))).toBeInTheDocument()
  })
})
