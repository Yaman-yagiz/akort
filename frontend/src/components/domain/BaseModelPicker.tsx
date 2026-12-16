import { useState } from 'react'
import { useTranslation } from 'react-i18next'
import { Alert, Button, Checkbox, Field, Select } from '@/components/ui'
import { useBaseModels, useDetectedHardware } from '@/hooks/queries'
import { formatParamCount } from '@/lib/format'
import type { CatalogModel, FormTemplate } from '@/lib/trainingForm'
import type { Page } from '@/lib/types'

/**
 * Taban model secimi (R7 / UX-3 / UX-4).
 *
 * Iki cikmaz vardi:
 * 1. "Yalnizca dogrulanmis" varsayilan acikti; dogrulama baska donanimda
 *    yapildiysa (katalog RTX olcumleri, makine Apple Silicon) liste BOS
 *    kaliyor ve neden bos oldugu yazmiyordu (BUG-ui-2). Artik varsayilan
 *    SUNUCUNUN soyledigine gore secilir: bu makinede dogrulanmis model
 *    varsa acik, yoksa kapali (nedeni yazilir). Kullanici filtreyi acip
 *    bos liste gorurse "filtreyi kapat" ipucu tek tikla kapatir.
 * 2. Liste yalnizca modaliteye gore suzuluyordu: LLM SFT seciliyken BERT
 *    de listeleniyordu. API'nin `task_type` parametresi kullanilir; gorev
 *    icin isaretli model yoksa modalitedeki tum modellere dusulur.
 *
 * Her satir, dogrulamanin HANGI donanimda yapildigini soyler; baska bir
 * makinedeki olcum "bu makinede dogrulandi" diye sunulmaz.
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
  // null = kullanici secmedi; varsayilan dogrulanmis model olup olmadigina
  // gore belirlenir.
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

  // Gorev icin isaretli model yoksa modalitedeki tum modeller.
  const taskFallback = forTask.isSuccess && taskItems.length === 0 && modalityItems.length > 0
  const allItems = taskFallback ? modalityItems : taskItems

  // Varsayilan: bu makinede dogrulanmis model varsa filtre acik, yoksa
  // kapali. Liste gelene kadar kapali sayilir; bos bir secici gosterilmez.
  const verifiedEmpty = verified.isSuccess && verifiedItems.length === 0
  const verifiedAvailable = verified.isSuccess && verifiedItems.length > 0
  const selectedOutsideVerified =
    Boolean(value) && !verifiedItems.some((model) => model.id === value)
  const filterOn = verifiedPreference ?? verifiedAvailable
  // Liste disinda kalan bir secim (klon, onceki secim) filtreyi kapali tutar;
  // aksi halde secili model secicide gorunmezdi.
  const useVerified = filterOn && !(selectedOutsideVerified && verifiedPreference === null)
  // Kullanici filtreyi acikca acti ama bu makinede dogrulanmis model yok:
  // bos liste nedeniyle birlikte gosterilir, tek tikla kapatilir.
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
          // Dogrulanmis listeye donerken liste disinda kalan secim birakilir;
          // aksi halde secicide gorunmeyen bir model secili kalirdi.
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
