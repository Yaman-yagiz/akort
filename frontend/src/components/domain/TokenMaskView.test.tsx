import { render, screen } from '@testing-library/react'
import { afterEach, describe, expect, it } from 'vitest'
import { TokenMaskView } from './TokenMaskView'
import i18n from '@/i18n'
import type { TokenizationPreview } from '@/lib/types'

const PREVIEW: TokenizationPreview = {
  base_model: 'Qwen/Qwen2.5-0.5B-Instruct',
  chat_template_source: 'base_model',
  pad_token: '<|endoftext|>',
  eos_token: '<|im_end|>',
  bos_token: null,
  padding_side: 'right',
  vocab_size: 151936,
  max_seq_length: 1024,
  train_on_completions_only: true,
  warnings: [],
  fingerprint: 'abc123',
  length_stats: {
    sampled_rows: 200,
    min: 40,
    max: 220,
    mean: 96,
    p50: 90,
    p90: 150,
    p95: 180,
    p99: 210,
    over_max_seq_length_count: 0,
    over_max_seq_length_ratio: 0,
    histogram: [{ from: 40, to: 100, count: 120 }],
  },
  samples: [
    {
      source_index: 0,
      rendered_text: '<|im_start|>user\nSoru<|im_end|>\n<|im_start|>assistant\nCevap<|im_end|>',
      token_count: 12,
      loss_token_count: 3,
      loss_ratio: 0.25,
      truncated: false,
      messages: [
        { role: 'user', content: 'Soru' },
        { role: 'assistant', content: 'Cevap' },
      ],
      warnings: [],
      tokens: [
        { index: 0, id: 1, text: '<|im_start|>', in_loss: false, is_special: true },
        { index: 1, id: 2, text: 'user', in_loss: false, is_special: false },
        { index: 2, id: 3, text: 'Soru', in_loss: false, is_special: false },
        { index: 3, id: 4, text: 'Cevap', in_loss: true, is_special: false },
        { index: 4, id: 5, text: '<|im_end|>', in_loss: true, is_special: true },
      ],
    },
  ],
}

describe('TokenMaskView', () => {
  it('shows pad/eos token info', () => {
    render(<TokenMaskView preview={PREVIEW} />)
    expect(screen.getByText('<|endoftext|>')).toBeInTheDocument()
    expect(screen.getAllByText('<|im_end|>').length).toBeGreaterThan(0)
  })

  it('separates the loss mask at the token level', () => {
    render(<TokenMaskView preview={PREVIEW} />)
    const inLoss = screen.getByTitle('#3 · id=4')
    const masked = screen.getByTitle('#2 · id=3')
    expect(inLoss.className).toContain('bg-signal/25')
    expect(masked.className).toContain('bg-surface-raised')
  })

  it('reports the loss token count and ratio', () => {
    render(<TokenMaskView preview={PREVIEW} />)
    expect(screen.getByText(/Loss tokens: 3/)).toBeInTheDocument()
    expect(screen.getByText(/25.00%|Loss ratio/)).toBeInTheDocument()
  })
})

describe('TokenMaskView: warnings in the UI language', () => {
  // The server text is ASCII Turkish; it showed in Turkish in the English UI.
  const warned: TokenizationPreview = {
    ...PREVIEW,
    warnings: [
      {
        code: 'packing_enabled',
        message: '`packing` acik: egitimde belgeler birlestirilip 1024 token lik bloklara bolunur.',
      },
      { code: 'many_truncated_samples', message: "Orneklerin %12.5'i max_seq_length uzerinde." },
      // A warning whose numbers are not in the preview keeps the server's text.
      { code: 'preference_pair_preview', message: 'Gosterilen dizi: istem + secilen yanit.' },
      { code: 'yeni_bir_uyari', message: 'Sunucunun yeni uyarisi.' },
      // Unlearnable rows are described separately, in the UI-language warning.
      { code: 'completions_truncated', message: 'Cevap kesiliyor.' },
    ],
    length_stats: { ...PREVIEW.length_stats, over_max_seq_length_ratio: 0.125 },
    samples: [
      {
        ...PREVIEW.samples[0]!,
        token_count: 1200,
        truncated: true,
        warnings: [{ code: 'sample_truncated', message: 'Ornek 1200 token; kesilecek.' }],
      },
    ],
  }

  afterEach(() => i18n.changeLanguage('en'))

  it('translated in the English UI, numbers come from the preview; an unknown code with the server text', () => {
    render(<TokenMaskView preview={warned} />)
    expect(
      screen.getByText(i18n.t('training.tokenization.warnings.packing_enabled', { max: '1,024' })),
    ).toBeInTheDocument()
    expect(
      screen.getByText(
        i18n.t('training.tokenization.warnings.many_truncated_samples', {
          percent: '12.5%',
          max: '1,024',
        }),
      ),
    ).toBeInTheDocument()
    expect(
      screen.getByText(
        i18n.t('training.tokenization.warnings.sample_truncated', {
          tokens: '1,200',
          max: '1,024',
        }),
      ),
    ).toBeInTheDocument()
    expect(screen.getByText('Gosterilen dizi: istem + secilen yanit.')).toBeInTheDocument()
    expect(screen.getByText('Sunucunun yeni uyarisi.')).toBeInTheDocument()
    expect(screen.queryByText(/acik: egitimde/)).toBeNull()
    expect(screen.queryByText('Cevap kesiliyor.')).toBeNull()
  })

  it('when the server sends the rejected-answer count of a preference pair the warning is built in the UI language', () => {
    // The server sends the count in `detail.rejected_tokens` (formerly only in the Turkish text).
    const preference: TokenizationPreview = {
      ...PREVIEW,
      warnings: [],
      samples: [
        {
          ...PREVIEW.samples[0]!,
          warnings: [
            {
              code: 'preference_pair_preview',
              message: 'Gosterilen dizi: istem + secilen yanit. Reddedilen yanit (4 token).',
              detail: { rejected_tokens: 4 },
            },
          ],
        },
      ],
    }
    render(<TokenMaskView preview={preference} />)
    expect(
      screen.getByText(
        i18n.t('training.tokenization.warnings.preference_pair_preview', { rejected_tokens: 4 }),
      ),
    ).toBeInTheDocument()
    expect(screen.queryByText(/Gosterilen dizi/)).toBeNull()
  })

  it('a Turkish sentence is built in the Turkish UI', async () => {
    await i18n.changeLanguage('tr')
    render(<TokenMaskView preview={warned} />)
    expect(
      screen.getByText(/Örnek 1\.200 token; max_seq_length \(1\.024\) sonrası kesilecek\./),
    ).toBeInTheDocument()
  })
})
