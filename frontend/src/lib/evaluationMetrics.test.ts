import { describe, expect, it } from 'vitest'
import { measuredMetrics, reliabilityPoints, retrievalKeys } from './evaluationMetrics'

describe('guvenilirlik diyagrami noktalari', () => {
  it('bos kutulari atar ve tahmine gore siralar', () => {
    // Empty buckets came as (0, 0); the line went back to the start and made a loop.
    const bins = [
      { count: 0, mean_predicted: 0, observed_rate: 0 },
      { count: 5, mean_predicted: 0.29, observed_rate: 0.2 },
      { count: 33, mean_predicted: 0.33, observed_rate: 0.15 },
      { count: 0, mean_predicted: 0, observed_rate: 0 },
      { count: 10, mean_predicted: 0.61, observed_rate: 0.75 },
    ]
    expect(reliabilityPoints(bins)).toEqual([
      { predicted: 0.29, observed: 0.2 },
      { predicted: 0.33, observed: 0.15 },
      { predicted: 0.61, observed: 0.75 },
    ])
  })
})

describe('metrik listeleri', () => {
  it('getirme anahtarlari ada, sonra k degerine gore', () => {
    expect(
      retrievalKeys({ 'recall@10': 1, 'ndcg@5': 0.4, 'recall@1': 0.1, 'recall@5': 0.8, mrr: 0.4 }),
    ).toEqual(['ndcg@5', 'recall@1', 'recall@5', 'recall@10'])
  })

  it('tabloya her sayisal metrik girer; orneklem sayisi ve yargic ortalamasi girmez', () => {
    expect(
      measuredMetrics({
        rouge_l: 0.04,
        support: 8,
        judge_score: 3.8,
        judge: { mean: 3.8 },
        eval_loss: 3.3,
        broken: Number.NaN,
      }),
    ).toEqual(['eval_loss', 'rouge_l'])
  })
})

describe('guven araligi yontemi', () => {
  it('kodu ve eski Turkce metni ayni ceviriye baglar', async () => {
    const { default: i18n } = await import('@/i18n')
    await i18n.changeLanguage('en')
    const { intervalMethodText } = await import('./evaluationMetrics')
    expect(intervalMethodText('exp(eval_loss)')).toBe('exp of the eval_loss interval')
    expect(intervalMethodText("eval_loss araliginin exp'i")).toBe('exp of the eval_loss interval')
    expect(intervalMethodText('wilson_boundary')).toBe('Wilson (value at the edge of the scale)')
    expect(intervalMethodText('wilson+bootstrap')).toBe('Wilson + bootstrap')
    expect(intervalMethodText('gelecekteki_yontem')).toBe('gelecekteki_yontem')
    expect(intervalMethodText(null)).toBeNull()
  })
})
