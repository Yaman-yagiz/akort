import { screen } from '@testing-library/react'
import { describe, expect, it, vi } from 'vitest'
import i18n from '@/i18n'
import { renderWithProviders } from '@/test/utils'
import type { TokenizationPreview } from '@/lib/types'
import { TokenMaskView } from './TokenMaskView'

vi.mock('@/components/charts/SimpleCharts', () => ({ HistogramChart: () => null }))

const t = (key: string) => i18n.t(key)

function preview(noLoss: number, sampled: number): TokenizationPreview {
  return {
    model_ref: 'Qwen/Qwen2.5-1.5B-Instruct',
    chat_template_source: 'base_model',
    template_used: 'base_model',
    pad_token: '<|endoftext|>',
    eos_token: '<|im_end|>',
    bos_token: null,
    padding_side: 'right',
    vocab_size: 151643,
    max_seq_length: 1024,
    train_on_completions_only: true,
    samples: [],
    length_stats: {
      sampled_rows: sampled,
      min: 300,
      max: 13056,
      mean: 2400,
      p50: 2338,
      p90: 4086,
      p95: 5000,
      p99: 9000,
      over_max_seq_length_count: noLoss,
      over_max_seq_length_ratio: noLoss / sampled,
      no_loss_count: noLoss,
      no_loss_ratio: noLoss / sampled,
    },
    warnings: [
      {
        code: 'completions_truncated',
        message: 'ASCII sunucu metni (arayuzde gosterilmez)',
        detail: { rows: noLoss },
      },
    ],
    fingerprint: 'f',
  } as unknown as TokenizationPreview
}

describe('Tokenization preview: unlearnable rows', () => {
  it('if most rows are unlearnable it says in the UI language that training will not start', () => {
    renderWithProviders(<TokenMaskView preview={preview(1642, 2000)} />)
    expect(screen.getByText(t('training.tokenization.noLossBlocked'))).toBeInTheDocument()
    expect(screen.getByText(/1,642 of 2,000 inspected rows \(82.1%\)/)).toBeInTheDocument()
    // The same warning is not shown a second time with the server's ASCII text.
    expect(screen.queryByText(/ASCII sunucu metni/)).toBeNull()
  })

  it('a few rows only get a warning (they are dropped from training)', () => {
    renderWithProviders(<TokenMaskView preview={preview(12, 2000)} />)
    expect(screen.queryByText(t('training.tokenization.noLossBlocked'))).toBeNull()
    expect(screen.getByText(/12 of 2,000 inspected rows/)).toBeInTheDocument()
  })
})
