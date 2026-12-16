import { Plus, Trash2 } from 'lucide-react'
import { useTranslation } from 'react-i18next'
import { Button, Checkbox, Field, Input, NumberField, Select, Textarea } from '@/components/ui'
import { useBaseModels } from '@/hooks/queries'
import { RUBRIC_MAX, judgeProblem, type RubricItem, type SuiteSettings } from '@/lib/suiteSettings'

export function SuiteSettingsFields({
  taskType,
  value,
  onChange,
}: {
  taskType: string
  value: SuiteSettings
  onChange: (next: SuiteSettings) => void
}) {
  const { t } = useTranslation()
  const generative = taskType === 'llm-sft'
  const classification = taskType === 'text-classification'
  const { data: baseModels } = useBaseModels({ limit: 200 })
  const judgeModels = (baseModels?.items ?? []).filter((model) =>
    model.task_types.includes('llm-sft'),
  )
  const set = (patch: Partial<SuiteSettings>) => onChange({ ...value, ...patch })
  const problem = judgeProblem(value)

  function updateRubric(index: number, patch: Partial<RubricItem>) {
    set({ rubric: value.rubric.map((item, i) => (i === index ? { ...item, ...patch } : item)) })
  }

  return (
    <div className="space-y-4" data-testid="suite-settings">
      <div className="grid gap-3 sm:grid-cols-2">
        <Field
          label={t('evaluations.suiteSettings.split')}
          hint={t('evaluations.suiteSettings.splitHint')}
        >
          <Select
            value={value.split}
            onChange={(event) => set({ split: event.target.value as SuiteSettings['split'] })}
          >
            <option value="test">{'test'}</option>
            <option value="validation">{'validation'}</option>
          </Select>
        </Field>
        <Field
          label={t('evaluations.suiteSettings.maxSamples')}
          hint={t('evaluations.suiteSettings.maxSamplesHint')}
        >
          <Input
            type="number"
            min={1}
            value={value.maxSamples ?? ''}
            onChange={(event) =>
              set({ maxSamples: event.target.value === '' ? null : Number(event.target.value) })
            }
            placeholder={t('evaluations.suiteSettings.allRows')}
          />
        </Field>
      </div>

      {classification && (
        <div className="grid gap-3 sm:grid-cols-2">
          <Field
            label={t('evaluations.suiteSettings.positiveLabel')}
            hint={t('evaluations.suiteSettings.positiveLabelHint')}
          >
            <Input
              value={value.positiveLabel}
              onChange={(event) => set({ positiveLabel: event.target.value })}
              placeholder={t('evaluations.suiteSettings.automatic')}
            />
          </Field>
          <Field
            label={t('evaluations.suiteSettings.subgroupField')}
            hint={t('evaluations.suiteSettings.subgroupFieldHint')}
          >
            <Input
              value={value.subgroupField}
              onChange={(event) => set({ subgroupField: event.target.value })}
            />
          </Field>
        </div>
      )}

      {generative && (
        <>
          <Field label={t('evaluations.suiteSettings.systemPrompt')}>
            <Textarea
              rows={2}
              maxLength={4000}
              value={value.systemPrompt}
              onChange={(event) => set({ systemPrompt: event.target.value })}
            />
          </Field>
          <div className="space-y-3 rounded-panel border border-line p-3">
            <Checkbox
              checked={value.judgeEnabled}
              onChange={(event) => set({ judgeEnabled: event.target.checked })}
              label={
                <span className="text-xs font-medium text-ink">
                  {t('evaluations.suiteSettings.judge')}
                </span>
              }
            />
            <p className="text-2xs text-ink-faint">{t('evaluations.suiteSettings.judgeHint')}</p>
            {value.judgeEnabled && (
              <>
                <Field label={t('evaluations.suiteSettings.judgeModel')} required>
                  <Select
                    value={value.judgeModelId}
                    onChange={(event) => set({ judgeModelId: event.target.value })}
                    aria-label={t('evaluations.suiteSettings.judgeModel')}
                  >
                    <option value="">—</option>
                    {judgeModels.map((model) => (
                      <option key={model.id} value={model.id}>
                        {model.display_name}
                      </option>
                    ))}
                  </Select>
                </Field>
                <div className="space-y-2">
                  <p className="label-caps">{t('evaluations.suiteSettings.rubric')}</p>
                  {value.rubric.map((item, index) => (
                    <div key={index} className="flex items-start gap-2">
                      <Input
                        className="w-36"
                        value={item.key}
                        onChange={(event) => updateRubric(index, { key: event.target.value })}
                        aria-label={t('evaluations.suiteSettings.rubricKey', { n: index + 1 })}
                        placeholder="dogruluk"
                      />
                      <Input
                        className="flex-1"
                        value={item.description}
                        onChange={(event) =>
                          updateRubric(index, { description: event.target.value })
                        }
                        aria-label={t('evaluations.suiteSettings.rubricDescription', {
                          n: index + 1,
                        })}
                        placeholder={t('evaluations.suiteSettings.rubricPlaceholder')}
                      />
                      {value.rubric.length > 1 && (
                        <Button
                          size="icon"
                          variant="ghost"
                          aria-label={t('evaluations.suiteSettings.rubricRemove', { n: index + 1 })}
                          onClick={() =>
                            set({ rubric: value.rubric.filter((_, i) => i !== index) })
                          }
                        >
                          <Trash2 className="h-3.5 w-3.5" aria-hidden />
                        </Button>
                      )}
                    </div>
                  ))}
                  {value.rubric.length < RUBRIC_MAX && (
                    <Button
                      size="sm"
                      variant="ghost"
                      onClick={() =>
                        set({ rubric: [...value.rubric, { key: '', description: '' }] })
                      }
                    >
                      <Plus className="h-3.5 w-3.5" aria-hidden />
                      {t('evaluations.suiteSettings.rubricAdd')}
                    </Button>
                  )}
                </div>
                <div className="grid grid-cols-2 gap-3">
                  <Field label={t('evaluations.suiteSettings.scaleMin')}>
                    <NumberField
                      value={value.scaleMin}
                      min={1}
                      max={9}
                      onValueChange={(scaleMin) => set({ scaleMin })}
                      aria-label={t('evaluations.suiteSettings.scaleMin')}
                    />
                  </Field>
                  <Field label={t('evaluations.suiteSettings.scaleMax')}>
                    <NumberField
                      value={value.scaleMax}
                      min={2}
                      max={10}
                      onValueChange={(scaleMax) => set({ scaleMax })}
                      aria-label={t('evaluations.suiteSettings.scaleMax')}
                    />
                  </Field>
                </div>
                {problem && (
                  <p className="text-2xs text-warn" data-testid="judge-problem">
                    {t(problem as never)}
                  </p>
                )}
              </>
            )}
          </div>
        </>
      )}
    </div>
  )
}
