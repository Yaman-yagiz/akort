import { render, screen } from '@testing-library/react'
import { describe, expect, it } from 'vitest'
import i18n from '@/i18n'
import { AnswerMetricsPanel } from './RagPage'
import type { RagAnswerMetrics } from '@/lib/types'

const t = (key: string, options?: Record<string, unknown>) => i18n.t(key, options)

const ANSWERS: RagAnswerMetrics = {
  queries: 200,
  answered: 200,
  failed: 0,
  scored: 200,
  answer_rouge_l: 0.31,
  answer_exact_match: 0,
  latency_ms_p50: 4200,
  latency_ms_p95: 6100,
  completion_tokens_mean: 120,
  model: 'hukuk',
  context_top_n: 0,
  closed_book: true,
  max_tokens: 256,
}

describe('Closed-book baseline', () => {
  it('a measurement without context is labeled closed book, not "0 chunks"', () => {
    render(<AnswerMetricsPanel answers={ANSWERS} />)
    expect(
      screen.getByText(
        t('rag.answers.descriptionClosedBook', { scored: 200, queries: 200, model: 'hukuk' }),
      ),
    ).toBeInTheDocument()
  })

  it('a measurement with context states the chunk count', () => {
    render(<AnswerMetricsPanel answers={{ ...ANSWERS, context_top_n: 5, closed_book: false }} />)
    expect(
      screen.getByText(
        t('rag.answers.description', { scored: 200, queries: 200, model: 'hukuk', topN: 5 }),
      ),
    ).toBeInTheDocument()
  })
})
