import { describe, expect, it } from 'vitest'
import { DEFAULT_SUITE_SETTINGS, buildSuiteConfig, judgeProblem } from './suiteSettings'

describe('Set ayarlari: metric_config yamasi', () => {
  it('varsayilanda yalnizca olculen bolum yazilir', () => {
    expect(buildSuiteConfig('text-classification', DEFAULT_SUITE_SETTINGS)).toEqual({
      split: 'test',
    })
  })

  it('gorev tipinde anlamsiz alanlar yazilmaz', () => {
    const settings = {
      ...DEFAULT_SUITE_SETTINGS,
      systemPrompt: 'Kisa cevap ver.',
      subgroupField: 'kurum',
      positiveLabel: 'saldiri',
      maxSamples: 50,
    }
    expect(buildSuiteConfig('text-classification', settings)).toEqual({
      split: 'test',
      max_samples: 50,
      subgroup_field: 'kurum',
      positive_label: 'saldiri',
    })
    expect(buildSuiteConfig('llm-sft', settings)).toEqual({
      split: 'test',
      max_samples: 50,
      system_prompt: 'Kisa cevap ver.',
    })
  })

  it('yargic acikken rubrik ve olcek sunucunun bicimiyle yazilir', () => {
    const settings = {
      ...DEFAULT_SUITE_SETTINGS,
      judgeEnabled: true,
      judgeModelId: 'model-1',
      rubric: [
        { key: ' dogruluk ', description: ' Yanit dogru mu? ' },
        { key: '', description: '' },
      ],
      scaleMin: 1,
      scaleMax: 4,
    }
    expect(buildSuiteConfig('llm-sft', settings).judge).toEqual({
      enabled: true,
      base_model_id: 'model-1',
      rubric: [{ key: 'dogruluk', description: 'Yanit dogru mu?' }],
      scale: [1, 4],
    })
    expect(judgeProblem(settings)).toBeNull()
  })

  it('sunucunun reddedecegi yargic ayarini once soyler', () => {
    const base = { ...DEFAULT_SUITE_SETTINGS, judgeEnabled: true, judgeModelId: 'model-1' }
    expect(judgeProblem({ ...base, judgeModelId: '' })).toBe(
      'evaluations.suiteSettings.judgeModelMissing',
    )
    expect(judgeProblem({ ...base, rubric: [{ key: '', description: '' }] })).toBe(
      'evaluations.suiteSettings.rubricMissing',
    )
    expect(judgeProblem({ ...base, rubric: [{ key: 'a', description: '' }] })).toBe(
      'evaluations.suiteSettings.rubricIncomplete',
    )
    expect(
      judgeProblem({
        ...base,
        rubric: [
          { key: 'a', description: 'x' },
          { key: 'a', description: 'y' },
        ],
      }),
    ).toBe('evaluations.suiteSettings.rubricDuplicate')
    expect(
      judgeProblem({ ...base, rubric: [{ key: 'a', description: 'x' }], scaleMin: 5, scaleMax: 5 }),
    ).toBe('evaluations.suiteSettings.scaleInvalid')
    expect(judgeProblem({ ...DEFAULT_SUITE_SETTINGS })).toBeNull()
  })
})
