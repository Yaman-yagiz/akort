/**
 * Degerlendirme seti olusturma penceresinin gelismis ayarlari ve onlarin
 * `metric_config` yamasi (sunucu kurallari: services/judge.resolve).
 */

/** Rubrigin bir olcutu (`metric_config.judge.rubric[]`). */
export interface RubricItem {
  key: string
  description: string
}

/** Set olusturma penceresinin gelismis ayarlari. Bos alan gonderilmez. */
export interface SuiteSettings {
  split: 'test' | 'validation'
  maxSamples: number | null
  systemPrompt: string
  subgroupField: string
  positiveLabel: string
  judgeEnabled: boolean
  judgeModelId: string
  rubric: RubricItem[]
  scaleMin: number
  scaleMax: number
}

export const DEFAULT_SUITE_SETTINGS: SuiteSettings = {
  split: 'test',
  maxSamples: null,
  systemPrompt: '',
  subgroupField: '',
  positiveLabel: '',
  judgeEnabled: false,
  judgeModelId: '',
  rubric: [{ key: 'dogruluk', description: '' }],
  scaleMin: 1,
  scaleMax: 5,
}

/** Sunucunun rubrik kurallari (`services/judge.resolve`): 1-6 olcut, olcek 1-10. */
export const RUBRIC_MAX = 6

/**
 * Gelismis ayarlarin `metric_config` yamasi. Yalnizca gorev tipinde anlamli
 * olan ve doldurulmus alanlar yazilir; gerisi sunucu varsayilanina kalir.
 */
export function buildSuiteConfig(
  taskType: string,
  settings: SuiteSettings,
): Record<string, unknown> {
  const config: Record<string, unknown> = { split: settings.split }
  if (settings.maxSamples !== null && settings.maxSamples > 0) {
    config.max_samples = settings.maxSamples
  }
  if (taskType === 'llm-sft') {
    if (settings.systemPrompt.trim()) config.system_prompt = settings.systemPrompt.trim()
    if (settings.judgeEnabled) {
      config.judge = {
        enabled: true,
        base_model_id: settings.judgeModelId || null,
        // Tamamen bos satir atilir; yarim satir sunucuya gider ve reddedilir
        // (pencere bunu `judgeProblem` ile once soyler).
        rubric: settings.rubric
          .map((item) => ({ key: item.key.trim(), description: item.description.trim() }))
          .filter((item) => item.key || item.description),
        scale: [settings.scaleMin, settings.scaleMax],
      }
    }
  }
  if (taskType === 'text-classification') {
    if (settings.subgroupField.trim()) config.subgroup_field = settings.subgroupField.trim()
    if (settings.positiveLabel.trim()) config.positive_label = settings.positiveLabel.trim()
  }
  return config
}

/** Yargic acikken eksik olan (gonderilirse sunucunun reddedecegi) ilk sey. */
export function judgeProblem(settings: SuiteSettings): string | null {
  if (!settings.judgeEnabled) return null
  if (!settings.judgeModelId) return 'evaluations.suiteSettings.judgeModelMissing'
  const filled = settings.rubric.filter((item) => item.key.trim() || item.description.trim())
  if (filled.length === 0) return 'evaluations.suiteSettings.rubricMissing'
  if (filled.some((item) => !item.key.trim() || !item.description.trim())) {
    return 'evaluations.suiteSettings.rubricIncomplete'
  }
  const keys = filled.map((item) => item.key.trim())
  if (new Set(keys).size !== keys.length) return 'evaluations.suiteSettings.rubricDuplicate'
  if (settings.scaleMin < 1 || settings.scaleMax > 10 || settings.scaleMin >= settings.scaleMax) {
    return 'evaluations.suiteSettings.scaleInvalid'
  }
  return null
}
