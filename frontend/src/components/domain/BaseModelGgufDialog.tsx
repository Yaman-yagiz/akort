import { useMemo, useState } from 'react'
import { useTranslation } from 'react-i18next'
import { Alert, Button, Checkbox, Dialog, Field, Input, NumberField, Select } from '@/components/ui'
import { useBaseModels, useCreateExport, useDatasetVersions, useDatasets } from '@/hooks/queries'
import { ApiError } from '@/lib/api'
import { formatParamCount } from '@/lib/format'
import type { BaseModel, ExportJob, Uuid } from '@/lib/types'

/** llama-quantize does not produce these without an importance matrix (imatrix) (same list as the server). */
const IMATRIX_REQUIRED = new Set(['IQ1_S', 'IQ1_M', 'IQ2_XXS', 'IQ2_XS', 'IQ2_S'])

/** Selectable types, largest to smallest (the server's GGUF_EXPORT_KEYS list). */
const ALL_TYPES = [
  'BF16',
  'F16',
  'Q8_0',
  'Q6_K',
  'Q5_K_M',
  'Q5_K_S',
  'Q5_1',
  'Q5_0',
  'Q4_K_M',
  'Q4_K_S',
  'Q4_1',
  'Q4_0',
  'IQ4_NL',
  'IQ4_XS',
  'Q3_K_L',
  'Q3_K_M',
  'Q3_K_S',
  'IQ3_M',
  'IQ3_S',
  'IQ3_XS',
  'IQ3_XXS',
  'Q2_K',
  'IQ2_M',
  'IQ2_S',
  'IQ2_XS',
  'IQ2_XXS',
  'IQ1_M',
  'IQ1_S',
] as const

/**
 * Preset series. The "full series" follows the common community series
 * (bartowski, unsloth): the older Q4_1/Q5_x and the merely experimental IQ1 are left out.
 */
const PRESETS: Record<'recommended' | 'full', string[]> = {
  recommended: ['Q8_0', 'Q6_K', 'Q5_K_M', 'Q4_K_M'],
  full: [
    'BF16',
    'Q8_0',
    'Q6_K',
    'Q5_K_M',
    'Q5_K_S',
    'Q4_K_M',
    'Q4_K_S',
    'Q4_0',
    'IQ4_NL',
    'IQ4_XS',
    'Q3_K_L',
    'Q3_K_M',
    'Q3_K_S',
    'IQ3_M',
    'IQ3_XS',
    'IQ3_XXS',
    'Q2_K',
    'IQ2_M',
    'IQ2_S',
  ],
}

interface TextSourceState {
  enabled: boolean
  datasetId: string
  versionId: string
  field: string
  split: string
  chunks: number
  context: number
}

const SPLITS = ['', 'train', 'validation', 'test'] as const

function TextSourceFields({
  section,
  projectId,
  value,
  onChange,
}: {
  section: 'imatrix' | 'evaluation'
  projectId: Uuid
  value: TextSourceState
  onChange: (next: TextSourceState) => void
}) {
  const { t } = useTranslation()
  const { data: datasets } = useDatasets({ project_id: projectId, modality: 'text', limit: 100 })
  const { data: versions } = useDatasetVersions(value.datasetId || undefined)
  const ready = (versions ?? []).filter((version) => version.status === 'ready')
  const set = (patch: Partial<TextSourceState>) => onChange({ ...value, ...patch })

  return (
    <fieldset className="space-y-3 rounded-panel border border-line p-3">
      <Checkbox
        checked={value.enabled}
        onChange={(event) => set({ enabled: event.target.checked })}
        label={t(`exports.baseGguf.${section}.enable`)}
      />
      <p className="text-2xs text-ink-faint">{t(`exports.baseGguf.${section}.hint`)}</p>
      {value.enabled && (
        <div className="grid grid-cols-2 gap-3">
          <Field label={t('exports.baseGguf.dataset')}>
            <Select
              value={value.datasetId}
              onChange={(event) => set({ datasetId: event.target.value, versionId: '' })}
            >
              <option value="">—</option>
              {(datasets?.items ?? []).map((dataset) => (
                <option key={dataset.id} value={dataset.id}>
                  {dataset.name}
                </option>
              ))}
            </Select>
          </Field>
          <Field label={t('exports.baseGguf.version')}>
            <Select
              value={value.versionId}
              onChange={(event) => set({ versionId: event.target.value })}
              disabled={!value.datasetId}
            >
              <option value="">—</option>
              {ready.map((version) => (
                <option key={version.id} value={version.id}>
                  v{version.version_no}
                </option>
              ))}
            </Select>
          </Field>
          <Field label={t('exports.baseGguf.field')}>
            <Input value={value.field} onChange={(event) => set({ field: event.target.value })} />
          </Field>
          <Field label={t('exports.baseGguf.split')}>
            <Select value={value.split} onChange={(event) => set({ split: event.target.value })}>
              {SPLITS.map((split) => (
                <option key={split} value={split}>
                  {split || t('exports.baseGguf.allSplits')}
                </option>
              ))}
            </Select>
          </Field>
          <Field label={t('exports.baseGguf.chunks')} hint={t('exports.baseGguf.chunksHint')}>
            <NumberField
              value={value.chunks}
              onValueChange={(chunks) => set({ chunks })}
              min={1}
              max={2000}
            />
          </Field>
          <Field label={t('exports.baseGguf.context')}>
            <NumberField
              value={value.context}
              onValueChange={(context) => set({ context })}
              min={128}
              max={8192}
              step={128}
            />
          </Field>
        </div>
      )}
    </fieldset>
  )
}

function textSource(value: TextSourceState) {
  if (!value.enabled || !value.versionId) return undefined
  return {
    dataset_version_id: value.versionId,
    text_field: value.field.trim() || 'text',
    split: value.split || null,
    chunks: value.chunks,
    context: value.context,
  }
}

/**
 * Converts a catalog base model into a GGUF series without training.
 *
 * The imatrix and evaluation text are read from a ready dataset version of the
 * same project. Calibration and evaluation should not use the same text: pick a
 * different dataset or split.
 */
export function BaseModelGgufDialog({
  open,
  onClose,
  projectId,
  onCreated,
}: {
  open: boolean
  onClose: () => void
  projectId: Uuid | null
  onCreated: (job: ExportJob) => void
}) {
  const { t } = useTranslation()
  const { data: models } = useBaseModels({ modality: 'text', task_type: 'llm-sft', limit: 200 })
  const convertible = useMemo(
    () =>
      ((models?.items ?? []) as BaseModel[]).filter(
        (model) => (model.weights_format ?? 'hf') === 'hf',
      ),
    [models],
  )
  const [baseModelId, setBaseModelId] = useState('')
  const [types, setTypes] = useState<Set<string>>(new Set(PRESETS.recommended))
  const [outtype, setOuttype] = useState<'bf16' | 'f16'>('bf16')
  const [prefix, setPrefix] = useState('')
  const empty: TextSourceState = {
    enabled: false,
    datasetId: '',
    versionId: '',
    field: 'text',
    split: '',
    chunks: 200,
    context: 512,
  }
  const [imatrix, setImatrix] = useState<TextSourceState>(empty)
  const [evaluation, setEvaluation] = useState<TextSourceState>({ ...empty, chunks: 40 })
  const [keepSeries, setKeepSeries] = useState(false)
  const [releaseSeries, setReleaseSeries] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const create = useCreateExport()

  const imatrixOn = imatrix.enabled && Boolean(imatrix.versionId)
  const blocked = [...types].filter((type) => IMATRIX_REQUIRED.has(type) && !imatrixOn)
  const canSubmit =
    Boolean(projectId) && Boolean(baseModelId) && types.size > 0 && blocked.length === 0

  function toggle(type: string, checked: boolean) {
    setTypes((previous) => {
      const next = new Set(previous)
      if (checked) next.add(type)
      else next.delete(type)
      return next
    })
  }

  async function submit() {
    if (!projectId) return
    setError(null)
    const ordered = ALL_TYPES.filter((type) => types.has(type))
    try {
      const job = await create.mutateAsync({
        base_model_id: baseModelId,
        project_id: projectId,
        target: 'gguf',
        config: {
          quantizations: ordered,
          outtype,
          ...(prefix.trim() ? { file_prefix: prefix.trim() } : {}),
          ...(textSource(imatrix) ? { imatrix: textSource(imatrix) } : {}),
          ...(textSource(evaluation) ? { evaluation: textSource(evaluation) } : {}),
          ...(keepSeries ? { keep_series: true, release_series: releaseSeries } : {}),
        },
      })
      onCreated(job)
      onClose()
    } catch (exception) {
      setError(exception instanceof ApiError ? exception.message : t('errors.unknown'))
    }
  }

  return (
    <Dialog
      open={open}
      onClose={onClose}
      size="xl"
      title={t('exports.baseGguf.title')}
      description={t('exports.baseGguf.description')}
      footer={
        <>
          <Button variant="ghost" onClick={onClose}>
            {t('app.cancel')}
          </Button>
          <Button onClick={() => void submit()} disabled={!canSubmit} loading={create.isPending}>
            {t('exports.baseGguf.start', { count: types.size })}
          </Button>
        </>
      }
    >
      <div className="space-y-4">
        {!projectId && <Alert tone="warn">{t('exports.baseGguf.noProject')}</Alert>}
        <Field label={t('exports.baseGguf.model')}>
          <Select value={baseModelId} onChange={(event) => setBaseModelId(event.target.value)}>
            <option value="">—</option>
            {convertible.map((model) => (
              <option key={model.id} value={model.id}>
                {model.display_name} · {formatParamCount(model.param_count)}
                {model.license ? ` · ${model.license}` : ''}
              </option>
            ))}
          </Select>
        </Field>
        <div className="grid grid-cols-2 gap-3">
          <Field label={t('exports.baseGguf.outtype')} hint={t('exports.baseGguf.outtypeHint')}>
            <Select
              value={outtype}
              onChange={(event) => setOuttype(event.target.value as 'bf16' | 'f16')}
            >
              <option value="bf16">BF16</option>
              <option value="f16">F16</option>
            </Select>
          </Field>
          <Field label={t('exports.baseGguf.prefix')} hint={t('exports.baseGguf.prefixHint')}>
            <Input
              value={prefix}
              placeholder="Akort-Bilge-9B-base"
              onChange={(event) => setPrefix(event.target.value)}
            />
          </Field>
        </div>

        <div className="space-y-2">
          <div className="flex flex-wrap items-center gap-2">
            <p className="label-caps">{t('exports.baseGguf.types')}</p>
            {(['recommended', 'full'] as const).map((preset) => (
              <Button
                key={preset}
                size="sm"
                variant="ghost"
                onClick={() => setTypes(new Set(PRESETS[preset]))}
              >
                {t(`exports.baseGguf.presets.${preset}`)}
              </Button>
            ))}
          </div>
          <div className="grid grid-cols-4 gap-1.5 sm:grid-cols-7">
            {ALL_TYPES.map((type) => (
              <Checkbox
                key={type}
                checked={types.has(type)}
                onChange={(event) => toggle(type, event.target.checked)}
                label={<span className="font-mono text-2xs">{type}</span>}
              />
            ))}
          </div>
          {blocked.length > 0 && (
            <Alert tone="warn">
              {t('exports.baseGguf.needsImatrix', { types: blocked.join(', ') })}
            </Alert>
          )}
        </div>

        {projectId && (
          <>
            <TextSourceFields
              section="imatrix"
              projectId={projectId}
              value={imatrix}
              onChange={setImatrix}
            />
            <TextSourceFields
              section="evaluation"
              projectId={projectId}
              value={evaluation}
              onChange={setEvaluation}
            />
          </>
        )}
        <fieldset className="space-y-2 rounded-panel border border-line p-3">
          <Checkbox
            checked={keepSeries}
            onChange={(event) => setKeepSeries(event.target.checked)}
            label={t('exports.baseGguf.series.keep')}
          />
          <p className="text-2xs text-ink-faint">{t('exports.baseGguf.series.keepHint')}</p>
          {keepSeries && (
            <Checkbox
              checked={releaseSeries}
              onChange={(event) => setReleaseSeries(event.target.checked)}
              label={t('exports.baseGguf.series.release')}
            />
          )}
        </fieldset>
        {imatrixOn &&
          evaluation.enabled &&
          imatrix.versionId === evaluation.versionId &&
          imatrix.split === evaluation.split && (
            <Alert tone="warn">{t('exports.baseGguf.sameText')}</Alert>
          )}
        {error && <Alert tone="danger">{error}</Alert>}
      </div>
    </Dialog>
  )
}
