import { ArrowLeft, CheckCircle2, Circle, Sparkles } from 'lucide-react'
import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { useTranslation } from 'react-i18next'
import { Link, useNavigate, useSearchParams } from 'react-router-dom'
import { BaseModelPicker } from '@/components/domain/BaseModelPicker'
import { ConfigForm, defaultsFromSchema, fieldCounts } from '@/components/domain/ConfigForm'
import { InstructionMixPanel } from '@/components/domain/InstructionMixPanel'
import { MIX_RATIO_FIELD, MIX_VERSION_FIELD } from '@/lib/instructionMix'
import { GetCodeDialog } from '@/components/domain/GetCodeDialog'
import { GpuDeviceSelect } from '@/components/domain/GpuDeviceSelect'
import type { ChecklistItem } from '@/components/domain/PreflightFixList'
import { RunConfigPreview } from '@/components/domain/RunConfigPreview'
import { TemplatePicker } from '@/components/domain/TemplatePicker'
import { TokenMaskView } from '@/components/domain/TokenMaskView'
import { TrainingSummaryCard } from '@/components/domain/TrainingSummaryCard'
import { PageBody, PageHeader } from '@/components/layout/AppShell'
import {
  Alert,
  Button,
  Checkbox,
  Field,
  Input,
  LoadingPanel,
  Panel,
  PanelBody,
  PanelHeader,
  Select,
  toast,
} from '@/components/ui'
import {
  useBaseModel,
  useCreateJob,
  useDataset,
  useDatasets,
  useDatasetVersion,
  useDatasetVersions,
  useGpuDevices,
  useInitFromCandidates,
  useJob,
  usePreflight,
  useRunPreview,
  useTemplates,
  useTokenizationPreview,
} from '@/hooks/queries'
import { ApiError } from '@/lib/api'
import { formatNumber } from '@/lib/format'
import {
  acceptsDataset,
  buildJobBody,
  describeFix,
  prefillFromSearch,
  splitIssues,
  type FormTemplate,
  type TrainingPreflight,
} from '@/lib/trainingForm'
import { cn } from '@/lib/utils'
import { useAuthStore } from '@/store/auth'
import { useUiStore } from '@/store/ui'
import { MAX_UNLEARNABLE_RATIO } from '@/lib/types'
import type { Dataset, JsonSchemaProperty, RunPreview, TokenizationPreview } from '@/lib/types'
import { templateName } from '@/lib/templateName'

const SECTION = {
  task: 'training-section-task',
  data: 'training-section-data',
  model: 'training-section-model',
  config: 'training-section-config',
  preview: 'training-section-preview',
} as const

const NAME_FIELD_ID = 'training-job-name'

/** Values accepted by the template's `dataset_format` field, if it has one. */
function formatOptions(property: JsonSchemaProperty | undefined): string[] {
  if (!property) return []
  if (property.enum) return property.enum
  return (property.anyOf ?? []).flatMap((variant) => variant.enum ?? [])
}

function jumpTo(id: string) {
  const element = document.getElementById(id)
  element?.scrollIntoView?.({ behavior: 'smooth', block: 'start' })
  const focusable =
    id === SECTION.task
      ? document.getElementById(NAME_FIELD_ID)
      : element?.querySelector<HTMLElement>('button, input, [tabindex="0"]')
  focusable?.focus?.({ preventScroll: true })
}

/**
 * New training: a task-first, sectioned single page (R5).
 *
 * Not a wizard: preflight and VRAM are live on every change, so the user
 * sees the setting and the result at once. The sticky summary on the right
 * holds the checklist, the estimates and "Kuyruga al". `?from=<jobId>` clones
 * a job, `?dataset=<id>` preselects the dataset (and a template that accepts it).
 */
/** The server's default queue priority (`JobCreate.priority`). */
const PRIORITY_DEFAULT = 100

/** Integer between 1-1000; null if invalid (the form is not submitted). */
function parsePriority(text: string): number | null {
  const value = Number(text)
  return text.trim() !== '' && Number.isInteger(value) && value >= 1 && value <= 1000 ? value : null
}

export default function NewTrainingPage() {
  const { t } = useTranslation()
  // Creating a dataset needs `dataset:write`; the action is hidden from users without it.
  const canAddData = useAuthStore((state) => state.can('dataset:write'))
  const navigate = useNavigate()
  const [searchParams] = useSearchParams()
  const cloneFromId = searchParams.get('from') || undefined
  const datasetParam = searchParams.get('dataset') || undefined
  const projectId = useUiStore((state) => state.activeProjectId)
  const setActiveProject = useUiStore((state) => state.setActiveProject)
  // If a clone or "Train with this data" points to a record in another project,
  // the form opens in that project's context; otherwise the dataset would
  // not show in the list and the job would be queued in the wrong project.
  const [projectSwitched, setProjectSwitched] = useState(false)
  const adoptRecordProject = useCallback(
    (recordProjectId: string | undefined) => {
      if (recordProjectId && recordProjectId !== projectId) {
        setActiveProject(recordProjectId)
        setProjectSwitched(true)
      }
    },
    [projectId, setActiveProject],
  )

  const { data: templateData, isLoading: templatesLoading } = useTemplates()
  const templates = useMemo(
    () => (Array.isArray(templateData) ? (templateData as FormTemplate[]) : []),
    [templateData],
  )
  const [templateKey, setTemplateKey] = useState('llm-sft-lora')
  const template = templates.find((item) => item.key === templateKey)

  const [name, setName] = useState('')
  const [priorityText, setPriorityText] = useState(String(PRIORITY_DEFAULT))
  // Card on machines with more than one GPU; null = Automatic (the picker is hidden on one card).
  const [deviceIndex, setDeviceIndex] = useState<number | null>(null)
  const { data: gpuDevices } = useGpuDevices()
  const [datasetId, setDatasetId] = useState('')
  const [versionId, setVersionId] = useState('')
  const [baseModelId, setBaseModelId] = useState('')
  // Start from the weights of an earlier version (SFT -> DPO).
  // Empty = start from scratch from the catalog base model.
  const [initFromVersionId, setInitFromVersionId] = useState('')
  const [modelName, setModelName] = useState('')
  const [showAdvanced, setShowAdvanced] = useState(false)
  const [config, setConfig] = useState<Record<string, unknown>>({})
  // The cloned job's config: written OVER the defaults once the template loads.
  const [configSeed, setConfigSeed] = useState<{
    templateKey: string
    config: Record<string, unknown>
  } | null>(null)
  const [preview, setPreview] = useState<TokenizationPreview | null>(null)
  const [previewApproved, setPreviewApproved] = useState(false)
  const [preflightResult, setPreflightResult] = useState<TrainingPreflight | null>(null)
  // Why the preflight request was rejected (e.g. an out-of-range value): the
  // error used to be swallowed and the user only saw a disabled "Kuyruga al".
  const [preflightError, setPreflightError] = useState<ApiError | null>(null)
  const [runPreview, setRunPreview] = useState<RunPreview | null>(null)
  // The queueing rejection is shown next to "Kuyruga al" (sticky summary), the
  // preview rejection in the preview panel. Both used to be a single alert at
  // the VERY TOP of the long form: a user clicking further down did not see why.
  const [error, setError] = useState<string | null>(null)
  const [previewError, setPreviewError] = useState<string | null>(null)
  const [codeOpen, setCodeOpen] = useState(false)

  // The SERVER picks the chainable versions; the UI does not repeat the rule itself.
  const { data: chainCandidates } = useInitFromCandidates({
    projectId,
    templateKey,
    baseModelId: baseModelId || undefined,
    enabled: Boolean(template?.supports_init_from),
  })
  const chainableVersions = chainCandidates ?? []

  const { data: datasets } = useDatasets({ project_id: projectId ?? undefined, limit: 100 })
  const { data: paramDataset } = useDataset(cloneFromId ? undefined : datasetParam)
  const knownDatasets = useMemo(() => {
    const items: Dataset[] = Array.isArray(datasets?.items) ? [...datasets.items] : []
    if (paramDataset && !items.some((item) => item.id === paramDataset.id)) items.push(paramDataset)
    return items
  }, [datasets, paramDataset])

  // Formats accepted by the template + modality. Both are checked: IMDB is
  // text and the SFT template is text too, but its format is not among the
  // ones the template accepts.
  const compatibleDatasets = useMemo(
    () => (template ? knownDatasets.filter((dataset) => acceptsDataset(template, dataset)) : []),
    [knownDatasets, template],
  )
  const selectedDataset = knownDatasets.find((dataset) => dataset.id === datasetId)

  const { data: versions } = useDatasetVersions(datasetId || undefined)
  const { data: selectedModel } = useBaseModel(baseModelId || undefined)

  const preflight = usePreflight()
  const previewConfig = useRunPreview()
  const tokenizationPreview = useTokenizationPreview()
  const createJob = useCreateJob()

  /* ------------------------------ Clone (?from=) ---------------------------- */

  // From the hardware page: template, base model and recommended config (`?template=`).
  const prefillApplied = useRef(false)
  useEffect(() => {
    if (prefillApplied.current || cloneFromId || templates.length === 0) return
    const prefill = prefillFromSearch(searchParams)
    if (!prefill.templateKey || !templates.some((item) => item.key === prefill.templateKey)) return
    prefillApplied.current = true
    setTemplateKey(prefill.templateKey)
    setConfigSeed({ templateKey: prefill.templateKey, config: prefill.config })
    if (prefill.baseModelId) setBaseModelId(prefill.baseModelId)
  }, [cloneFromId, searchParams, templates])

  const { data: cloneJob, error: cloneError } = useJob(cloneFromId)
  const cloneVersion = useDatasetVersion(cloneJob?.dataset_version_id ?? undefined)
  const cloneApplied = useRef(false)
  useEffect(() => {
    if (cloneApplied.current || !cloneJob || templates.length === 0) return
    // Finding the dataset needs the dataset the version belongs to.
    if (cloneJob.dataset_version_id && cloneVersion.isLoading) return
    cloneApplied.current = true
    adoptRecordProject(cloneJob.project_id)
    setTemplateKey(cloneJob.template_key)
    setConfigSeed({ templateKey: cloneJob.template_key, config: cloneJob.config_json ?? {} })
    setName(t('trainingForm.clone.defaultName', { name: cloneJob.name }))
    setDatasetId(cloneVersion.data?.dataset_id ?? '')
    setVersionId(cloneJob.dataset_version_id ?? '')
    setBaseModelId(cloneJob.base_model_id ?? '')
  }, [cloneJob, cloneVersion.isLoading, cloneVersion.data, templates.length, t, adoptRecordProject])

  /* --------------------------- Dataset (?dataset=) -------------------------- */

  const datasetParamApplied = useRef(false)
  useEffect(() => {
    if (datasetParamApplied.current || !paramDataset || templates.length === 0) return
    datasetParamApplied.current = true
    adoptRecordProject(paramDataset.project_id)
    const current = templates.find((item) => item.key === templateKey)
    const target =
      current && acceptsDataset(current, paramDataset)
        ? current
        : templates.find((item) => acceptsDataset(item, paramDataset))
    if (target) setTemplateKey(target.key)
    setDatasetId(paramDataset.id)
    setVersionId('')
  }, [paramDataset, templates, templateKey, adoptRecordProject])

  /* ------------------------- Template -> defaults --------------------------- */

  // Defaults come from the schema the SERVER adjusted for this machine
  // (bf16 LoRA instead of 4-bit on MPS). The template object's key is
  // tracked, not its identity: a list refreshed in the background must not
  // reset the user's settings.
  const templateReady = Boolean(template)
  useEffect(() => {
    if (!template) return
    const seed = configSeed?.templateKey === template.key ? configSeed.config : {}
    setConfig({ ...defaultsFromSchema(template.config_schema), ...seed })
    setPreview(null)
    setPreviewApproved(false)
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [templateKey, templateReady, configSeed])

  // When the template changes, a dataset that no longer fits is dropped;
  // otherwise a selection not visible in the list would go to preflight.
  useEffect(() => {
    if (!template || !selectedDataset) return
    if (!acceptsDataset(template, selectedDataset)) {
      setDatasetId('')
      setVersionId('')
    }
  }, [template, selectedDataset])

  // If the template format also lives in the config (SFT), it is set to the dataset's.
  const datasetFormatProperty = template?.config_schema.properties?.dataset_format
  useEffect(() => {
    const format = selectedDataset?.dataset_format
    if (!format || !formatOptions(datasetFormatProperty).includes(format)) return
    setConfig((previous) =>
      previous.dataset_format === format ? previous : { ...previous, dataset_format: format },
    )
  }, [selectedDataset?.dataset_format, datasetFormatProperty, config.dataset_format])

  const readyVersions = useMemo(
    () => (versions ?? []).filter((version) => version.status === 'ready'),
    [versions],
  )
  const selectedVersion = readyVersions.find((version) => version.id === versionId)

  useEffect(() => {
    if (readyVersions.length > 0 && !readyVersions.some((v) => v.id === versionId)) {
      setVersionId(readyVersions[0]!.id)
    }
  }, [readyVersions, versionId])

  /* ------------------------------ Preflight (live) -------------------------- */

  // Preflight check on every change (Section 8.1): live VRAM gauge.
  //
  // The dependency list is kept COMPLETE (no eslint-disable). The rule used
  // to be silenced and "start from an earlier version" (`initFromVersionId`)
  // could slip out of the list: when the selection changed, preflight and the
  // config preview stayed on the old input (BUG-ui-18). `mutateAsync` is
  // stable in TanStack Query; `templateReady` is tracked instead of the
  // template object (a list refreshed in the background must not send extra requests).
  const runPreflight = preflight.mutateAsync
  const runConfigPreview = previewConfig.mutateAsync
  useEffect(() => {
    if (!projectId || !templateKey || !templateReady) return
    const body = {
      project_id: projectId,
      template_key: templateKey,
      config,
      dataset_version_id: versionId || null,
      base_model_id: baseModelId || null,
      init_from_model_version_id: initFromVersionId || null,
      ...(deviceIndex !== null ? { device_index: deviceIndex } : {}),
    }
    const timer = setTimeout(() => {
      runPreflight(body)
        .then((result) => {
          setPreflightResult(result as TrainingPreflight)
          setPreflightError(null)
        })
        .catch((error: unknown) => {
          setPreflightResult(null)
          setPreflightError(error instanceof ApiError ? error : null)
        })

      // The config that goes to the container is refreshed at the same time: while
      // changing the form, the user sees what is built behind it in sync.
      runConfigPreview(body)
        .then(setRunPreview)
        .catch(() => setRunPreview(null))
    }, 350)
    return () => clearTimeout(timer)
  }, [
    projectId,
    templateKey,
    templateReady,
    config,
    versionId,
    baseModelId,
    initFromVersionId,
    deviceIndex,
    runPreflight,
    runConfigPreview,
  ])

  // If the chaining source is no longer valid (the template does not support
  // chaining, or the server no longer counts that version as a candidate for
  // this base model), the selection is dropped; a hidden selection must not go to preflight.
  const supportsInitFrom = Boolean(template?.supports_init_from)
  useEffect(() => {
    if (!initFromVersionId) return
    const stale =
      (templateReady && !supportsInitFrom) ||
      (chainCandidates !== undefined &&
        !chainCandidates.some((version) => version.id === initFromVersionId))
    if (stale) setInitFromVersionId('')
  }, [initFromVersionId, templateReady, supportsInitFrom, chainCandidates])

  function updateConfig(key: string, value: unknown) {
    setConfig((previous) => ({ ...previous, [key]: value }))
    setPreviewApproved(false)
  }

  function applyFix(fix: Record<string, unknown>) {
    setConfig((previous) => ({ ...previous, ...fix }))
    setPreviewApproved(false)
    toast('ok', t('trainingForm.fix.applied'), describeFix(fix))
  }

  async function handlePreview() {
    if (!versionId || !baseModelId) return
    setPreviewError(null)
    try {
      const result = await tokenizationPreview.mutateAsync({
        template_key: templateKey,
        config,
        dataset_version_id: versionId,
        base_model_id: baseModelId,
        sample_count: 3,
      })
      setPreview(result)
      setPreviewApproved(false)
    } catch (exception) {
      setPreviewError(exception instanceof ApiError ? exception.message : t('errors.unknown'))
    }
  }

  const requiresPreview = template?.requires_tokenization_preview ?? false
  // If more than half of the rows have their answer truncated, the training script
  // stops anyway (data_error): stop here instead of queueing and failing minutes later.
  const previewUnlearnable = (preview?.length_stats.no_loss_ratio ?? 0) > MAX_UNLEARNABLE_RATIO
  const previewReady =
    !requiresPreview || (preview !== null && previewApproved && !previewUnlearnable)
  const priority = parsePriority(priorityText)
  const canSubmit =
    Boolean(projectId && template && name.trim() && preflightResult?.can_queue && previewReady) &&
    priority !== null &&
    !createJob.isPending

  const jobBody = buildJobBody({
    projectId: projectId ?? '',
    name,
    templateKey,
    config,
    versionId,
    baseModelId,
    initFromVersionId,
    modelName,
    previewFingerprint: preview?.fingerprint ?? null,
    priority: priority ?? undefined,
    deviceIndex,
  })

  async function handleSubmit() {
    if (!projectId) return
    setError(null)
    try {
      const job = await createJob.mutateAsync(jobBody)
      toast('ok', t('training.queued'), job.name)
      navigate(`/app/runs/${job.id}`)
    } catch (exception) {
      setError(exception instanceof ApiError ? exception.message : t('errors.unknown'))
    }
  }

  // Ctrl/Cmd+Enter: only while the form can be queued.
  const submitRef = useRef({ canSubmit, handleSubmit })
  submitRef.current = { canSubmit, handleSubmit }
  useEffect(() => {
    function onKeyDown(event: KeyboardEvent) {
      if (event.key !== 'Enter' || !(event.ctrlKey || event.metaKey)) return
      if (!submitRef.current.canSubmit) return
      event.preventDefault()
      void submitRef.current.handleSubmit()
    }
    window.addEventListener('keydown', onKeyDown)
    return () => window.removeEventListener('keydown', onKeyDown)
  }, [])

  if (templatesLoading) return <LoadingPanel rows={8} className="m-6" />

  const { blocking, warnings, infos } = splitIssues(preflightResult?.issues ?? [])
  const needsDataset = (template?.accepted_formats.length ?? 0) > 0
  const mixable = Boolean(template?.config_schema.properties?.[MIX_VERSION_FIELD])
  const hiddenFields = [
    ...(datasetFormatProperty ? ['dataset_format'] : []),
    // The instruction-retention mix has its own panel (with the dataset picker).
    ...(mixable ? [MIX_VERSION_FIELD, MIX_RATIO_FIELD] : []),
  ]
  const counts = template ? fieldCounts(template.config_schema, hiddenFields, config) : null
  const hardwareOverrides = template?.hardware_defaults?.overrides ?? {}
  const hardware = template?.hardware_defaults

  // Things the user has not picked yet: not errors, missing items (R5a).
  const checklist: ChecklistItem[] = [
    ...(!projectId
      ? [{ key: 'project', label: t('trainingForm.checklist.project'), done: false }]
      : []),
    {
      key: 'task',
      label: t('trainingForm.checklist.task'),
      done: Boolean(template),
      targetId: SECTION.task,
    },
    ...(needsDataset
      ? [
          {
            key: 'dataset',
            label: t('trainingForm.checklist.dataset'),
            done: Boolean(versionId),
            targetId: SECTION.data,
          },
        ]
      : []),
    ...(template?.requires_base_model
      ? [
          {
            key: 'baseModel',
            label: t('trainingForm.checklist.baseModel'),
            done: Boolean(baseModelId),
            targetId: SECTION.model,
          },
        ]
      : []),
    {
      key: 'name',
      label: t('trainingForm.checklist.name'),
      done: Boolean(name.trim()),
      targetId: SECTION.task,
    },
    ...(requiresPreview
      ? [
          {
            key: 'preview',
            label: t('trainingForm.checklist.preview'),
            done: previewReady,
            targetId: SECTION.preview,
          },
        ]
      : []),
  ]

  const steps: Array<{ id: string; label: string; done: boolean }> = [
    { id: SECTION.task, label: t('trainingForm.sections.task'), done: Boolean(template) },
    ...(needsDataset
      ? [{ id: SECTION.data, label: t('trainingForm.sections.data'), done: Boolean(versionId) }]
      : []),
    ...(template?.requires_base_model
      ? [{ id: SECTION.model, label: t('trainingForm.sections.model'), done: Boolean(baseModelId) }]
      : []),
    {
      id: SECTION.config,
      label: t('trainingForm.sections.config'),
      done: blocking.length === 0 && Boolean(preflightResult),
    },
    ...(requiresPreview
      ? [{ id: SECTION.preview, label: t('trainingForm.sections.preview'), done: previewReady }]
      : []),
  ]
  const stepNumber = (id: string) => steps.findIndex((step) => step.id === id) + 1

  const notSelected = (
    <span className="text-ink-faint">{t('trainingForm.summary.notSelected')}</span>
  )
  const summaryRows = [
    {
      label: t('trainingForm.summary.task'),
      value: template ? templateName(template) : notSelected,
    },
    ...(needsDataset
      ? [
          {
            label: t('trainingForm.summary.dataset'),
            value: selectedDataset
              ? `${selectedDataset.name}${selectedVersion ? ` v${selectedVersion.version_no}` : ''}`
              : notSelected,
          },
        ]
      : []),
    ...(template?.requires_base_model
      ? [
          {
            label: t('trainingForm.summary.model'),
            value: (baseModelId && selectedModel?.display_name) || notSelected,
          },
        ]
      : []),
    ...(preflightResult?.hardware?.backend
      ? [
          {
            label: t('trainingForm.summary.machine'),
            value: `${preflightResult.hardware.gpu_model ?? '—'} · ${preflightResult.hardware.backend}`,
          },
        ]
      : []),
    // The backend the job will ACTUALLY run (auto's resolution); this is written to the job record.
    ...(preflightResult?.training_backend?.backend
      ? [
          {
            label: t('trainingForm.summary.trainingBackend'),
            value: (
              <span data-testid="training-backend">
                {t(`trainingBackend.${preflightResult.training_backend.backend}`)}
              </span>
            ),
          },
        ]
      : []),
  ]

  return (
    <>
      <PageHeader
        title={
          cloneJob ? t('trainingForm.clone.title', { name: cloneJob.name }) : t('training.newRun')
        }
        description={t('training.subtitle')}
        actions={
          <Link to="/app/runs">
            <Button size="sm" variant="ghost">
              <ArrowLeft className="h-3.5 w-3.5" />
              {t('app.back')}
            </Button>
          </Link>
        }
      />
      <PageBody className="space-y-4 pb-24">
        {cloneJob && (
          <Alert tone="info">{t('trainingForm.clone.notice', { name: cloneJob.name })}</Alert>
        )}
        {projectSwitched && <Alert tone="info">{t('trainingForm.projectSwitched')}</Alert>}
        {cloneFromId && cloneError && !cloneJob && (
          <Alert tone="warn">{t('trainingForm.clone.failed')}</Alert>
        )}

        <div className="grid gap-4 lg:grid-cols-[minmax(0,1fr)_320px] xl:grid-cols-[150px_minmax(0,1fr)_320px]">
          <StepRail
            steps={steps}
            label={t('trainingForm.stepNav')}
            className="hidden xl:sticky xl:top-6 xl:block xl:self-start"
          />
          <div className="min-w-0 space-y-4">
            <StepRail
              steps={steps}
              label={t('trainingForm.stepNav')}
              horizontal
              className="xl:hidden"
            />

            <Panel id={SECTION.task}>
              <PanelHeader
                title={
                  <SectionTitle n={stepNumber(SECTION.task)} label={t('trainingForm.taskTitle')} />
                }
                description={t('trainingForm.taskDescription')}
              />
              <PanelBody className="space-y-4">
                <TemplatePicker
                  templates={templates}
                  value={templateKey}
                  onChange={setTemplateKey}
                  compatibleCount={(item) =>
                    knownDatasets.filter((dataset) => acceptsDataset(item, dataset)).length
                  }
                />
                <div className="grid gap-4 border-t border-line pt-4 sm:grid-cols-2">
                  <Field label={t('training.jobName')} required>
                    <Input
                      id={NAME_FIELD_ID}
                      value={name}
                      onChange={(event) => setName(event.target.value)}
                      placeholder="qlora-v1"
                    />
                  </Field>
                  <Field label={t('training.modelName')} hint={t('training.modelNameHint')}>
                    <Input
                      value={modelName}
                      onChange={(event) => setModelName(event.target.value)}
                    />
                  </Field>
                  <Field
                    label={t('training.priority')}
                    hint={t('training.priorityHint')}
                    error={priority === null ? t('training.priorityInvalid') : undefined}
                  >
                    <Input
                      type="number"
                      min={1}
                      max={1000}
                      step={1}
                      value={priorityText}
                      onChange={(event) => setPriorityText(event.target.value)}
                    />
                  </Field>
                  <GpuDeviceSelect
                    devices={gpuDevices?.multi_gpu ? gpuDevices.devices : []}
                    value={deviceIndex}
                    onChange={setDeviceIndex}
                  />
                </div>
              </PanelBody>
            </Panel>

            {needsDataset && template && (
              <Panel id={SECTION.data}>
                <PanelHeader
                  title={
                    <SectionTitle
                      n={stepNumber(SECTION.data)}
                      label={t('trainingForm.dataTitle')}
                    />
                  }
                  description={t('trainingForm.dataDescription', {
                    formats: template.accepted_formats.join(', '),
                  })}
                />
                <PanelBody className="grid gap-4 sm:grid-cols-2">
                  <Field label={t('datasets.title')} required>
                    <Select
                      value={datasetId}
                      onChange={(event) => {
                        setDatasetId(event.target.value)
                        setVersionId('')
                      }}
                    >
                      <option value="">{t('trainingForm.datasetPlaceholder')}</option>
                      {compatibleDatasets.map((dataset) => (
                        <option key={dataset.id} value={dataset.id}>
                          {`${dataset.name} · ${dataset.dataset_format}`}
                        </option>
                      ))}
                    </Select>
                  </Field>
                  <Field label={t('datasets.version')} required>
                    <Select
                      value={versionId}
                      onChange={(event) => setVersionId(event.target.value)}
                      disabled={readyVersions.length === 0}
                    >
                      {readyVersions.length === 0 && <option value="">—</option>}
                      {readyVersions.map((version) => (
                        <option key={version.id} value={version.id}>
                          v{version.version_no} · {formatNumber(version.row_count)}{' '}
                          {t('datasets.rowCount').toLowerCase()}
                        </option>
                      ))}
                    </Select>
                  </Field>
                  {compatibleDatasets.length === 0 && (
                    <div className="sm:col-span-2">
                      <Alert
                        tone="warn"
                        actions={
                          canAddData ? (
                            <Link to="/app/datasets/new">
                              <Button size="sm" variant="secondary">
                                {t('trainingForm.createDataset')}
                              </Button>
                            </Link>
                          ) : undefined
                        }
                      >
                        {t('training.noCompatibleDataset', {
                          formats: template.accepted_formats.join(', '),
                        })}
                      </Alert>
                    </div>
                  )}
                  {datasetId && versions && readyVersions.length === 0 && (
                    <div className="sm:col-span-2">
                      <Alert tone="info">{t('trainingForm.noReadyVersion')}</Alert>
                    </div>
                  )}
                  {selectedDataset && datasetFormatProperty && (
                    <p className="text-2xs text-ink-faint sm:col-span-2">
                      {t('trainingForm.formatSynced', { format: selectedDataset.dataset_format })}
                    </p>
                  )}
                </PanelBody>
              </Panel>
            )}

            {template?.requires_base_model && (
              <Panel id={SECTION.model}>
                <PanelHeader
                  title={
                    <SectionTitle
                      n={stepNumber(SECTION.model)}
                      label={t('trainingForm.modelTitle')}
                    />
                  }
                  description={t('trainingForm.modelDescription')}
                />
                <PanelBody className="space-y-4">
                  <BaseModelPicker
                    key={template.key}
                    template={template}
                    value={baseModelId}
                    onChange={setBaseModelId}
                  />
                  {/* Chaining. The UI does not list ITSELF which templates support
                      it; it asks the server (`supports_init_from`). */}
                  {template.supports_init_from && (
                    <Field label={t('training.initFrom')} hint={t('training.initFromHint')}>
                      <Select
                        value={initFromVersionId}
                        onChange={(event) => setInitFromVersionId(event.target.value)}
                      >
                        <option value="">{t('training.initFromNone')}</option>
                        {chainableVersions.map((version) => (
                          <option key={version.id} value={version.id}>
                            {version.model_name} v{version.version_no}
                          </option>
                        ))}
                      </Select>
                    </Field>
                  )}
                </PanelBody>
              </Panel>
            )}

            <Panel id={SECTION.config}>
              <PanelHeader
                title={
                  <SectionTitle
                    n={stepNumber(SECTION.config)}
                    label={t('trainingForm.configTitle')}
                  />
                }
                description={t('trainingForm.configDescription')}
                actions={
                  counts && counts.advanced > 0 ? (
                    <Checkbox
                      checked={showAdvanced}
                      onChange={(event) => setShowAdvanced(event.target.checked)}
                      label={t('trainingForm.advancedToggle', { count: counts.advanced })}
                    />
                  ) : undefined
                }
              />
              <PanelBody className="space-y-4">
                {hardware && Object.keys(hardwareOverrides).length > 0 && (
                  <Alert tone="info">
                    {t('trainingForm.hardwareNote', {
                      machine: hardware.gpu_model ?? hardware.backend ?? '—',
                      backend: hardware.backend ?? '—',
                      changes: describeFix(hardwareOverrides),
                    })}
                  </Alert>
                )}
                {template && (
                  <ConfigForm
                    schema={template.config_schema}
                    values={config}
                    onChange={updateConfig}
                    showAdvanced={showAdvanced}
                    hiddenFields={hiddenFields}
                  />
                )}
                {template && mixable && (
                  <InstructionMixPanel
                    projectId={projectId}
                    mainVersionId={versionId}
                    values={config}
                    onChange={updateConfig}
                  />
                )}
              </PanelBody>
            </Panel>

            {requiresPreview && (
              <Panel id={SECTION.preview}>
                <PanelHeader
                  title={
                    <SectionTitle
                      n={stepNumber(SECTION.preview)}
                      label={t('training.tokenization.title')}
                    />
                  }
                  description={t('training.tokenization.description')}
                  actions={
                    <div className="flex items-center gap-2">
                      <Button
                        size="sm"
                        variant="secondary"
                        loading={tokenizationPreview.isPending}
                        disabled={!versionId || !baseModelId}
                        onClick={handlePreview}
                      >
                        <Sparkles className="h-3.5 w-3.5" />
                        {preview
                          ? t('training.tokenization.regenerate')
                          : t('training.tokenization.generate')}
                      </Button>
                      {preview && (
                        <Button
                          size="sm"
                          variant={previewApproved ? 'primary' : 'outline'}
                          onClick={() => setPreviewApproved(true)}
                          disabled={previewApproved}
                        >
                          <CheckCircle2 className="h-3.5 w-3.5" />
                          {previewApproved
                            ? t('training.tokenization.approved')
                            : t('training.tokenization.approve')}
                        </Button>
                      )}
                    </div>
                  }
                />
                <PanelBody className="space-y-3">
                  {previewError && <Alert tone="danger">{previewError}</Alert>}
                  {!versionId || !baseModelId ? (
                    <p className="text-xs text-ink-muted">
                      {t('trainingForm.previewNeedsSelection')}
                    </p>
                  ) : !preview ? (
                    <p className="text-xs text-ink-muted">
                      {t('training.tokenization.approveRequired')}
                    </p>
                  ) : (
                    <TokenMaskView preview={preview} />
                  )}
                </PanelBody>
              </Panel>
            )}

            <RunConfigPreview preview={runPreview} collapsible />
          </div>

          <aside className="space-y-4 lg:sticky lg:top-6 lg:self-start">
            {preflightError && <PreflightErrorAlert error={preflightError} />}
            {error && <Alert tone="danger">{error}</Alert>}
            <TrainingSummaryCard
              rows={summaryRows}
              preflight={preflightResult}
              vramExpected={Boolean(template?.requires_base_model)}
              onApplySuggestion={applyFix}
              checklist={checklist}
              blocking={blocking}
              warnings={warnings}
              infos={infos}
              onApplyFix={applyFix}
              onJump={jumpTo}
              canSubmit={canSubmit}
              submitting={createJob.isPending}
              onSubmit={handleSubmit}
              onGetCode={() => setCodeOpen(true)}
            />
          </aside>
        </div>
      </PageBody>
      <GetCodeDialog
        open={codeOpen}
        onClose={() => setCodeOpen(false)}
        body={jobBody}
        previewPending={requiresPreview && !(preview && previewApproved)}
      />
    </>
  )
}

function SectionTitle({ n, label }: { n: number; label: string }) {
  return (
    <span className="inline-flex items-baseline gap-2">
      {n > 0 && <span className="font-mono text-xs text-ink-faint">{n}</span>}
      {label}
    </span>
  )
}

/** Navigation between sections; completion state is computed from the form. */
function StepRail({
  steps,
  label,
  horizontal = false,
  className,
}: {
  steps: Array<{ id: string; label: string; done: boolean }>
  label: string
  horizontal?: boolean
  className?: string
}) {
  return (
    <nav aria-label={label} className={className}>
      <ol
        className={cn(
          horizontal ? 'flex gap-1.5 overflow-x-auto pb-1' : 'space-y-1 border-l border-line pl-2',
        )}
      >
        {steps.map((step, index) => (
          <li key={step.id} className="shrink-0">
            <button
              type="button"
              onClick={() => jumpTo(step.id)}
              className={cn(
                'flex items-center gap-1.5 rounded-panel px-2 py-1 text-xs transition-colors',
                'text-ink-muted hover:bg-surface-raised hover:text-ink',
                horizontal && 'border border-line bg-surface-sunken',
              )}
            >
              {step.done ? (
                <CheckCircle2 className="h-3.5 w-3.5 text-ok" aria-hidden />
              ) : (
                <Circle className="h-3.5 w-3.5 text-ink-faint" aria-hidden />
              )}
              <span className="font-mono text-2xs text-ink-faint">{index + 1}</span>
              {step.label}
            </button>
          </li>
        ))}
      </ol>
    </nav>
  )
}

interface ConfigFieldError {
  field: string
  type: string
  context?: Record<string, string>
}

/**
 * Preflight rejection: if the template config is invalid, which field is
 * invalid and why (the server's `detail.fields` summary) is written in the UI language.
 */
function PreflightErrorAlert({ error }: { error: ApiError }) {
  const { t, i18n } = useTranslation()
  const detail = (error.detail ?? {}) as { fields?: ConfigFieldError[] }
  const fields = error.code === 'template_config_invalid' ? (detail.fields ?? []) : []
  if (fields.length === 0) return <Alert tone="danger">{error.message}</Alert>
  const label = (field: string) => {
    const key = `trainingForm.params.${field}`
    return i18n.exists(key) ? t(key as never) : field
  }
  const rule = (item: ConfigFieldError) => {
    const key = `validation.configRule.${item.type}`
    return i18n.exists(key)
      ? String(t(key as never, { ...item.context } as never))
      : t('validation.configRule.other', { type: item.type })
  }
  return (
    <Alert tone="danger" title={t('validation.configInvalidTitle')}>
      <ul className="list-disc space-y-0.5 pl-4">
        {fields.map((item) => (
          <li key={`${item.field}-${item.type}`}>
            <span className="font-medium text-ink">{label(item.field)}</span> {rule(item)}
          </li>
        ))}
      </ul>
    </Alert>
  )
}
