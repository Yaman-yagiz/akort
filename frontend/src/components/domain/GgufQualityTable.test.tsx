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

  it('warns when the saved reference does not reproduce its own perplexity', () => {
    renderWithProviders(
      <GgufQualityTable
        quality={{
          reference: { type: 'BF16', ppl: 127.6654 },
          quantizations: {
            Q4_K_M: {
              size_bytes: 7_381_392_064,
              kld_mean: 0.683639,
              same_top_p: 76.431,
              ppl: 147.675229,
              ppl_ratio: 1.389732,
              ppl_ratio_reference: 1.156737,
            },
          },
          reference_check: { ppl: 127.6654, stored_ppl: 106.2617, gap: -0.1677, consistent: false },
        }}
      />,
    )
    expect(screen.getByRole('note')).toHaveTextContent(/106[.,]262/)
    // The ratio column uses the reference pass, not the floored stored reference.
    expect(screen.getByText(/1[.,]1567/)).toBeInTheDocument()
    expect(screen.queryByText(/1[.,]3897/)).not.toBeInTheDocument()
  })

  it('lists the other GGUF files measured on the same text, with the reason one failed', () => {
    renderWithProviders(
      <GgufQualityTable
        quality={{
          reference: { type: 'BF16', ppl: 127.6654 },
          quantizations: { Q4_K_M: { size_bytes: 7_381_392_064, kld_mean: 0.683639 } },
          comparisons: {
            'unsloth/gemma-4-12B-it-GGUF/gemma-4-12B-it-Q4_K_M.gguf': {
              repo_id: 'unsloth/gemma-4-12B-it-GGUF',
              file: 'gemma-4-12B-it-Q4_K_M.gguf',
              revision: 'abc1234def',
              size_bytes: 7_300_000_000,
              kld_mean: 0.512345,
              same_top_p: 79.1,
            },
            'someone/Other-GGUF/other.gguf': {
              repo_id: 'someone/Other-GGUF',
              file: 'other.gguf',
              error: 'It could not be measured against the reference.',
            },
          },
        }}
      />,
    )
    expect(screen.getByText(t('exports.quality.compared'))).toBeInTheDocument()
    expect(
      screen.getByText(/unsloth\/gemma-4-12B-it-GGUF\/gemma-4-12B-it-Q4_K_M\.gguf @abc1234/),
    ).toBeInTheDocument()
    expect(screen.getByText(/0[.,]5123/)).toBeInTheDocument()
    expect(screen.getByText('It could not be measured against the reference.')).toBeInTheDocument()
  })

  it('says so when no measurement was requested', () => {
    renderWithProviders(
      <GgufQualityTable quality={{ quantizations: { Q4_K_M: { size_bytes: 10 } } }} />,
    )
    expect(screen.getByText(t('exports.quality.notMeasured'))).toBeInTheDocument()
  })
})
