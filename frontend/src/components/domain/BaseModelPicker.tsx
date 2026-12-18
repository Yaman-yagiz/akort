import { useState } from 'react'
import { useTranslation } from 'react-i18next'
import { Alert, Button, Checkbox, Field, Select } from '@/components/ui'
import { useBaseModels, useDetectedHardware } from '@/hooks/queries'
import { formatParamCount } from '@/lib/format'
import type { CatalogModel, FormTemplate } from '@/lib/trainingForm'
import type { Page } from '@/lib/types'

/**
 * Base model selection (R7 / UX-3 / UX-4).
 *
 * There were two dead ends:
 * 1. "Verified only" was on by default; if verification ran on other
 *    hardware (catalogue RTX measurements, machine Apple Silicon) the list
 *    stayed EMPTY and did not say why (BUG-ui-2). Now the default follows
 *    what the SERVER says: on if there is a verified model on this
 *    machine, otherwise off (with the reason). If the user turns the filter
 *    on and sees an empty list, the "turn off filter" hint turns it off in one click.
 * 2. The list was filtered only by modality: with LLM SFT selected, BERT
 *    was listed too. The API's `task_type` parameter is used; if no model
 *    is marked for the task, it falls back to all models of the modality.
 *
 * Each row says on WHICH hardware the verification was done; a measurement
 * from another machine is not presented as "verified on this machine".
 */
export function BaseModelPicker({
  template,
  value,
  onChange,
}: {
  template: FormTemplate
  value: string
  onChange: (id: string) => void
}) {
  const { t } = useTranslation()
  // null = the user has not chosen; the default depends on whether there is a
  // verified model.
  const [verifiedPreference, setVerifiedPreference] = useState<boolean | null>(null)
  const base = { modality: template.modality, limit: 100 }
  const verified = useBaseModels({ ...base, task_type: template.task_type, verified_only: true })
  const forTask = useBaseModels({ ...base, task_type: template.task_type })
  const forModality = useBaseModels(base)
  const { data: hardware } = useDetectedHardware()

  const items = (page: Page<CatalogModel> | undefined) =>
    Array.isArray(page?.items) ? (page.items as CatalogModel[]) : []
  const verifiedItems = items(verified.data)
  const taskItems = items(forTask.data)
  const modalityItems = items(forModality.data)

  // If no model is marked for the task, all models of the modality.
  const taskFallback = forTask.isSuccess && taskItems.length === 0 && modalityItems.length > 0
  const allItems = taskFallback ? modalityItems : taskItems

  // Default: filter on if there is a verified model on this machine, otherwise
  // off. Until the list arrives it counts as off; an empty picker is not shown.
  const verifiedEmpty = verified.isSuccess && verifiedItems.length === 0
  const verifiedAvailable = verified.isSuccess && verifiedItems.length > 0
  const selectedOutsideVerified =
    Boolean(value) && !verifiedItems.some((model) => model.id === value)
  const filterOn = verifiedPreference ?? verifiedAvailable
  // A selection outside the list (clone, earlier selection) keeps the filter off;
  // otherwise the selected model would not show in the picker.
  const useVerified = filterOn && !(selectedOutsideVerified && verifiedPreference === null)
  // The user explicitly turned the filter on but there is no verified model on this
  // machine: the empty list is shown with its reason and can be turned off in one click.
  const filterEmpty = useVerified && verifiedEmpty
  const models = useVerified ? verifiedItems : allItems

  const machine = hardware?.name ?? t('trainingForm.model.thisMachine')
  const measuredOn = [
    ...new Set(allItems.map((model) => model.verified_gpu_model).filter(Boolean)),
  ].join(', ')

  function verification(model: CatalogModel): string {
    if (model.is_verified_on_this_gpu) return `✓ ${t('trainingForm.model.verifiedHere')}`
    if ((model.is_verified ?? false) && model.verified_gpu_model) {
      return t('trainingForm.model.verifiedOn', { gpu: model.verified_gpu_model })
    }
    return t('trainingForm.model.unverified')
  }

  return (
    <div className="space-y-3">
      <Field label={t('training.baseModel')} required>
        <Select value={value} onChange={(event) => onChange(event.target.value)}>
          <option value="">{t('trainingForm.model.placeholder')}</option>
          {models.map((model) => (
            <option key={model.id} value={model.id}>
              {`${model.display_name} · ${formatParamCount(model.param_count)}${
                model.source && model.source !== 'hf'
                  ? ` · ${t(`localModels.sources.${model.source}` as never)}`
                  : ''
              } · ${verification(model)}`}
            </option>
          ))}
        </Select>
      </Field>
      <Checkbox
        checked={useVerified}
        onChange={(event) => {
          // Returning to the verified list drops a selection outside the list;
          // otherwise a model not visible in the picker would stay selected.
          if (event.target.checked && selectedOutsideVerified) onChange('')
          setVerifiedPreference(event.target.checked)
        }}
        label={t('trainingForm.model.verifiedOnly')}
      />
      {filterEmpty ? (
        <Alert
          tone="warn"
          actions={
            <Button size="sm" variant="secondary" onClick={() => setVerifiedPreference(false)}>
              {t('trainingForm.model.turnOffFilter')}
            </Button>
          }
        >
          {t('trainingForm.model.noneVerified', { machine })}
        </Alert>
      ) : (
        verifiedEmpty &&
        allItems.length > 0 && (
          <Alert tone="info">
            {measuredOn
              ? t('trainingForm.model.fallbackAll', { machine, gpus: measuredOn })
              : t('trainingForm.model.fallbackAllNoGpu', { machine })}
          </Alert>
        )
      )}
      {taskFallback && <Alert tone="info">{t('trainingForm.model.fallbackTask')}</Alert>}
      {forModality.isSuccess && modalityItems.length === 0 && (
        <Alert tone="warn">{t('trainingForm.model.empty')}</Alert>
      )}
    </div>
  )
}
