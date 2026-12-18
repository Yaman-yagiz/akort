import { ArrowLeft, CheckCircle2, Sparkles } from 'lucide-react'
import { useEffect, useMemo, useRef, useState } from 'react'
import { useTranslation } from 'react-i18next'
import { Link, useNavigate } from 'react-router-dom'
import { BaseModelPicker } from '@/components/domain/BaseModelPicker'
import { ConfigForm, defaultsFromSchema, fieldCounts } from '@/components/domain/ConfigForm'
import { SweepSpaceEditor } from '@/components/domain/SweepSpaceEditor'
import { TemplatePicker } from '@/components/domain/TemplatePicker'
import { TokenMaskView } from '@/components/domain/TokenMaskView'
import { PageBody, PageHeader } from '@/components/layout/AppShell'
import {
  Alert,
  Badge,
  Button,
  Checkbox,
  Field,
  Input,
  Panel,
  PanelBody,
  PanelHeader,
  Select,
  toast,
} from '@/components/ui'
import { Column, DataTable } from '@/components/ui/table'
import {
  useCreateSweep,
  useDatasets,
  useDatasetVersions,
  useSweepPlan,
  useTemplates,
  useTokenizationPreview,
} from '@/hooks/queries'
import { ApiError } from '@/lib/api'
import { formatDuration, formatVram, formatNumber } from '@/lib/format'
import { issueText, type ServerMessage } from '@/lib/serverText'
import { buildSearchSpace, initialRows, sweepableFields, type SweepRow } from '@/lib/sweepSpace'
import { acceptsDataset, type FormTemplate } from '@/lib/trainingForm'
import { useUiStore } from '@/store/ui'
import type { PreflightIssue, SweepPlan, SweepTrialPlan, TokenizationPreview } from '@/lib/types'

/** Fields that determine the tokenization preview (server: PREVIEW_BINDING_FIELDS). */
const PREVIEW_BOUND = [
  'dataset_format',
  'chat_template_source',
  'custom_chat_template',
  'system_prompt',
  'train_on_completions_only',
  'pad_token',
  'eos_token',
  'padding_side',
  'append_eos',
  'packing',
]

/** A template without a training template: it cannot be swept. */
const NOT_TRAINABLE = new Set(['evaluation-only'])

/** In a grid, the search space determines the trial count; the limit is the server's cap. */
const GRID_TRIAL_LIMIT = 50

interface RejectedTrial {
  overrides?: Record<string, unknown>
  code?: string | null
  reason?: string
  issues?: PreflightIssue[]
  detail?: Record<string, unknown>
}

interface CreateFailure {
  message: string
  issues: PreflightIssue[]
  rejected: RejectedTrial[]
}

/**
 * Trial-specific rejection reasons not covered by the common reason (once at the top).
 * The server returns every rejected combination with its reason; this list used to be
 * neither collected nor shown: when trials were rejected for different reasons (one VRAM,
 * one a field rule) the user only saw "hicbir deneme kuyruga alinamadi".
 */
function trialReasons(entry: RejectedTrial, commonCodes: Set<string>): string[] {
  const issues: ServerMessage[] = entry.issues?.length
    ? entry.issues
    : entry.code
      ? [{ code: entry.code, message: entry.reason, detail: entry.detail }]
      : []
  const own = issues.filter((issue) => !commonCodes.has(issue.code ?? ''))
  if (own.length > 0) return own.map((issue) => issueText(issue))
  return issues.length === 0 && entry.reason ? [entry.reason] : []
}

/**
 * New hyperparameter sweep.
 *
 * It used to be a dialog: LLM templates lacked the mandatory tokenization preview
 * (the sweep could never be started), the sample search space contained
 * `class_weighting` for every template, no fixed setting could be given, and when a
 * trial was rejected its reason was not visible. Now, on every change, the server
 * plans the sweep WITHOUT CREATING it: which combination will be queued, which will
 * be rejected and why, and the estimated VRAM/time are visible before starting.
 */
export default function NewSweepPage() {
  const { t } = useTranslation()
  const navigate = useNavigate()
  const projectId = useUiStore((state) => state.activeProjectId)

  const { data: templateData } = useTemplates()
  const templates = useMemo(
    () =>
      (Array.isArray(templateData) ? (templateData as FormTemplate[]) : []).filter(
        (item) => !NOT_TRAINABLE.has(item.key),
      ),
    [templateData],
  )

  const [name, setName] = useState('')
  const [modelName, setModelName] = useState('')
  const [templateKey, setTemplateKey] = useState('llm-sft-lora')
  const [datasetId, setDatasetId] = useState('')
  const [versionId, setVersionId] = useState('')
  const [baseModelId, setBaseModelId] = useState('')
  const [config, setConfig] = useState<Record<string, unknown>>({})
  const [showAdvanced, setShowAdvanced] = useState(false)
  const [rows, setRows] = useState<SweepRow[]>([])
  const [strategy, setStrategy] = useState<'grid' | 'random'>('grid')
  const [maxTrials, setMaxTrials] = useState('8')
  const [seed, setSeed] = useState('42')
  const [metricKey, setMetricKey] = useState('')
  const [preview, setPreview] = useState<TokenizationPreview | null>(null)
  const [previewApproved, setPreviewApproved] = useState(false)
  const [previewError, setPreviewError] = useState<string | null>(null)
  const [plan, setPlan] = useState<SweepPlan | null>(null)
  const [planError, setPlanError] = useState<string | null>(null)
  const [failure, setFailure] = useState<CreateFailure | null>(null)

  const template = templates.find((item) => item.key === templateKey)
  const requiresPreview = template?.requires_tokenization_preview ?? false
  const needsDataset = (template?.accepted_formats.length ?? 0) > 0

  const { data: datasets } = useDatasets({ project_id: projectId ?? undefined, limit: 100 })
  const knownDatasets = useMemo(
    () => (Array.isArray(datasets?.items) ? datasets.items : []),
    [datasets],
  )
  const compatibleDatasets = useMemo(
    () => (template ? knownDatasets.filter((dataset) => acceptsDataset(template, dataset)) : []),
    [knownDatasets, template],
  )
  const selectedDataset = knownDatasets.find((dataset) => dataset.id === datasetId)
  const { data: versions } = useDatasetVersions(datasetId || undefined)
  const readyVersions = useMemo(
    () => (versions ?? []).filter((version) => version.status === 'ready'),
    [versions],
  )

  const planSweep = useSweepPlan()
  const createSweep = useCreateSweep()
  const tokenizationPreview = useTokenizationPreview()

  /* ------------------------------ When the template changes -------------------------- */

  const datasetFormatProperty = template?.config_schema.properties?.dataset_format
  const excluded = useMemo(
    () => [
      ...(datasetFormatProperty ? ['dataset_format'] : []),
      ...(requiresPreview ? PREVIEW_BOUND : []),
    ],
    [datasetFormatProperty, requiresPreview],
  )
  const fields = useMemo(
    () => (template ? sweepableFields(template.config_schema, excluded) : []),
    [template, excluded],
  )

  // The template's key is tracked, not the template object's identity: a list
  // refreshed in the background must not reset the user's rows.
  const templateReady = Boolean(template)
  useEffect(() => {
    if (!template) return
    setConfig(defaultsFromSchema(template.config_schema))
    setRows(initialRows(fields))
    setMetricKey('')
    setPreview(null)
    setPreviewApproved(false)
    setPlan(null)
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [templateKey, templateReady])

  useEffect(() => {
    if (!template || !selectedDataset) return
    if (!acceptsDataset(template, selectedDataset)) {
      setDatasetId('')
      setVersionId('')
    }
  }, [template, selectedDataset])

  useEffect(() => {
    if (readyVersions.length > 0 && !readyVersions.some((version) => version.id === versionId)) {
      setVersionId(readyVersions[0]!.id)
    }
  }, [readyVersions, versionId])

  // If the template also carries the format in the config (SFT), it is synced with the dataset's.
  const datasetFormat = selectedDataset?.dataset_format
  useEffect(() => {
    if (!datasetFormat || !datasetFormatProperty) return
    setConfig((previous) =>
      previous.dataset_format === datasetFormat
        ? previous
        : { ...previous, dataset_format: datasetFormat },
    )
  }, [datasetFormat, datasetFormatProperty])

  // The preview approval depends on the dataset, the model and the render settings.
  const boundConfig = JSON.stringify(PREVIEW_BOUND.map((key) => config[key]))
  useEffect(() => {
    setPreviewApproved(false)
  }, [versionId, baseModelId, boundConfig])

  /* ------------------------------- Search space ------------------------------ */

  const built = useMemo(() => buildSearchSpace(rows, fields), [rows, fields])
  const rowErrors = Object.keys(built.errors).length > 0
  const sweptKeys = Object.keys(built.space)
  // Fields searched in the fixed settings are hidden (the value comes from the row). Fields
  // that determine the preview cannot be searched but can be set as FIXED.
  const fixedHidden = [...(datasetFormatProperty ? ['dataset_format'] : []), ...sweptKeys]
  const counts = template ? fieldCounts(template.config_schema, fixedHidden, config) : null
  const fingerprint = requiresPreview && previewApproved ? (preview?.fingerprint ?? null) : null

  const body = useMemo(
    () => ({
      project_id: projectId,
      name: name.trim(),
      template_key: templateKey,
      base_config: config,
      search_space: built.space,
      strategy,
      max_trials: strategy === 'grid' ? GRID_TRIAL_LIMIT : Number(maxTrials) || 1,
      seed: Number(seed) || 0,
      metric_key: metricKey || null,
      dataset_version_id: versionId || null,
      base_model_id: baseModelId || null,
      fine_tuned_model_name: modelName.trim() || null,
      tokenization_preview_fingerprint: fingerprint,
    }),
    [
      projectId,
      name,
      templateKey,
      config,
      built.space,
      strategy,
      maxTrials,
      seed,
      metricKey,
      versionId,
      baseModelId,
      modelName,
      fingerprint,
    ],
  )

  /* ------------------------------- Plan (live) ----------------------------- */

  const planKey = JSON.stringify({ ...body, name: undefined, fine_tuned_model_name: undefined })
  const runPlan = planSweep.mutateAsync
  // Only the response to the LATEST request is shown: if the user changes a field
  // while a 50-trial plan is slow to return, the old response must not overwrite
  // the new one.
  const planSequence = useRef(0)
  useEffect(() => {
    const sequence = ++planSequence.current
    if (!projectId || !templateReady || rowErrors || sweptKeys.length === 0) {
      setPlan(null)
      setPlanError(null)
      return
    }
    const timer = setTimeout(() => {
      runPlan(JSON.parse(planKey) as Record<string, unknown>)
        .then((result) => {
          if (sequence !== planSequence.current) return
          setPlan(result)
          setPlanError(null)
        })
        .catch((exception) => {
          if (sequence !== planSequence.current) return
          setPlan(null)
          setPlanError(exception instanceof ApiError ? exception.message : t('errors.unknown'))
        })
    }, 400)
    return () => clearTimeout(timer)
  }, [planKey, projectId, templateReady, rowErrors, sweptKeys.length, runPlan, t])

  /* ------------------------------ Actions ---------------------------------- */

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

  async function submit() {
    if (!projectId) return
    setFailure(null)
    try {
      const created = await createSweep.mutateAsync(body)
      toast('ok', t('sweeps.created'))
      navigate(`/app/sweeps?sweep=${created.id}`)
    } catch (exception) {
      if (exception instanceof ApiError) {
        const detail = exception.detail as {
          issues?: PreflightIssue[]
          rejected?: CreateFailure['rejected']
        }
        setFailure({
          message: exception.message,
          issues: Array.isArray(detail.issues) ? detail.issues : [],
          rejected: Array.isArray(detail.rejected) ? detail.rejected : [],
        })
      } else {
        setFailure({ message: t('errors.unknown'), issues: [], rejected: [] })
      }
    }
  }

  const previewReady = !requiresPreview || (preview !== null && previewApproved)
  const canSubmit =
    Boolean(projectId && template && name.trim() && plan && plan.viable > 0) &&
    !rowErrors &&
    previewReady &&
    !createSweep.isPending

  const blocker = !name.trim()
    ? t('sweeps.form.blockers.name')
    : !template
      ? t('sweeps.form.blockers.template')
      : rowErrors || sweptKeys.length === 0
        ? t('sweeps.form.blockers.space')
        : planError
          ? t('sweeps.form.blockers.planError')
          : !previewReady
            ? t('sweeps.form.blockers.preview')
            : plan && plan.viable === 0
              ? t('sweeps.form.blockers.noViable')
              : !plan
                ? t('sweeps.form.blockers.plan')
                : null

  return (
    <>
      <PageHeader
        title={t('sweeps.form.title')}
        description={t('sweeps.form.subtitle')}
        actions={
          <Link to="/app/sweeps">
            <Button size="sm" variant="ghost">
              <ArrowLeft className="h-3.5 w-3.5" />
              {t('app.back')}
            </Button>
          </Link>
        }
      />
      <PageBody className="space-y-4">
        <div className="grid gap-4 lg:grid-cols-[minmax(0,1fr)_340px]">
          <div className="min-w-0 space-y-4">
            <Panel>
              <PanelHeader
                title={t('trainingForm.taskTitle')}
                description={t('sweeps.form.taskDescription')}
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
                  <Field label={t('sweeps.name')} required>
                    <Input
                      value={name}
                      onChange={(event) => setName(event.target.value)}
                      placeholder={t('sweeps.form.namePlaceholder')}
                    />
                  </Field>
                  <Field label={t('training.modelName')} hint={t('sweeps.form.modelNameHint')}>
                    <Input
                      value={modelName}
                      onChange={(event) => setModelName(event.target.value)}
                    />
                  </Field>
                </div>
              </PanelBody>
            </Panel>

            {template && needsDataset && (
              <Panel>
                <PanelHeader
                  title={t('trainingForm.dataTitle')}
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
                      <Alert tone="warn">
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
                </PanelBody>
              </Panel>
            )}

            {template?.requires_base_model && (
              <Panel>
                <PanelHeader
                  title={t('trainingForm.modelTitle')}
                  description={t('trainingForm.modelDescription')}
                />
                <PanelBody>
                  <BaseModelPicker
                    key={template.key}
                    template={template}
                    value={baseModelId}
                    onChange={setBaseModelId}
                  />
                </PanelBody>
              </Panel>
            )}

            {template && (
              <Panel>
                <PanelHeader
                  title={t('sweeps.form.spaceTitle')}
                  description={t('sweeps.form.spaceDescription')}
                />
                <PanelBody className="space-y-3">
                  {requiresPreview && (
                    <p className="text-2xs text-ink-faint">{t('sweeps.form.boundFieldsNote')}</p>
                  )}
                  <SweepSpaceEditor
                    fields={fields}
                    rows={rows}
                    errors={built.errors}
                    onChange={setRows}
                  />
                  {sweptKeys.length > 0 && (
                    <details className="text-2xs text-ink-muted">
                      <summary className="cursor-pointer select-none">
                        {t('sweeps.form.asJson')}
                      </summary>
                      <pre className="mt-1.5 overflow-x-auto rounded-panel bg-surface-sunken p-2 font-mono text-2xs text-ink">
                        {JSON.stringify(built.space, null, 2)}
                      </pre>
                    </details>
                  )}
                </PanelBody>
              </Panel>
            )}

            {template && (
              <Panel>
                <PanelHeader
                  title={t('sweeps.form.fixedTitle')}
                  description={t('sweeps.form.fixedDescription')}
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
                <PanelBody>
                  <ConfigForm
                    schema={template.config_schema}
                    values={config}
                    onChange={(key, value) =>
                      setConfig((previous) => ({ ...previous, [key]: value }))
                    }
                    showAdvanced={showAdvanced}
                    hiddenFields={fixedHidden}
                  />
                </PanelBody>
              </Panel>
            )}

            {template && requiresPreview && (
              <Panel>
                <PanelHeader
                  title={t('training.tokenization.title')}
                  description={t('sweeps.form.previewDescription')}
                  actions={
                    <div className="flex items-center gap-2">
                      <Button
                        size="sm"
                        variant="secondary"
                        loading={tokenizationPreview.isPending}
                        disabled={!versionId || !baseModelId}
                        onClick={() => void handlePreview()}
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

            {template && (
              <SweepPlanPanel plan={plan} error={planError} pending={planSweep.isPending} />
            )}
          </div>

          <aside className="space-y-4 lg:sticky lg:top-6 lg:self-start">
            <Panel>
              <PanelHeader title={t('sweeps.form.searchTitle')} />
              <PanelBody className="space-y-4">
                <Field label={t('sweeps.strategy')}>
                  <Select
                    value={strategy}
                    onChange={(event) => setStrategy(event.target.value as 'grid' | 'random')}
                  >
                    <option value="grid">{t('sweeps.strategies.grid')}</option>
                    <option value="random">{t('sweeps.strategies.random')}</option>
                  </Select>
                </Field>
                {strategy === 'random' && (
                  <div className="grid grid-cols-2 gap-3">
                    <Field label={t('sweeps.maxTrials')}>
                      <Input
                        type="number"
                        min={1}
                        max={GRID_TRIAL_LIMIT}
                        value={maxTrials}
                        onChange={(event) => setMaxTrials(event.target.value)}
                      />
                    </Field>
                    <Field label={t('sweeps.seed')}>
                      <Input
                        type="number"
                        min={0}
                        value={seed}
                        onChange={(event) => setSeed(event.target.value)}
                      />
                    </Field>
                  </div>
                )}
                <p className="text-2xs text-ink-faint">
                  {strategy === 'grid'
                    ? t('sweeps.form.gridHint', { limit: GRID_TRIAL_LIMIT })
                    : t('sweeps.seedHint')}
                </p>
                <Field label={t('sweeps.metric')} hint={t('sweeps.metricHint')}>
                  <Select
                    value={metricKey || plan?.metric_key || ''}
                    onChange={(event) => setMetricKey(event.target.value)}
                    disabled={!plan}
                  >
                    {!plan && <option value="">—</option>}
                    {plan?.metric_options.map((option) => (
                      <option key={option} value={option}>
                        {option}
                      </option>
                    ))}
                  </Select>
                </Field>
                {plan && (
                  <p className="text-2xs text-ink-muted">
                    {plan.lower_is_better
                      ? t('sweeps.form.lowerIsBetter')
                      : t('sweeps.form.higherIsBetter')}
                  </p>
                )}
              </PanelBody>
            </Panel>

            <Panel>
              <PanelBody className="space-y-3">
                {failure && (
                  <Alert tone="danger">
                    <p>{failure.message}</p>
                    {failure.issues.length > 0 && (
                      <ul className="mt-1 list-disc space-y-0.5 pl-4 text-2xs">
                        {failure.issues.map((issue) => (
                          <li key={issue.code}>{issueText(issue)}</li>
                        ))}
                      </ul>
                    )}
                    <RejectedTrials failure={failure} />
                  </Alert>
                )}
                <Button
                  variant="primary"
                  className="w-full"
                  onClick={() => void submit()}
                  disabled={!canSubmit}
                  loading={createSweep.isPending}
                >
                  {t('sweeps.create')}
                </Button>
                <p className="text-2xs text-ink-muted" aria-live="polite">
                  {blocker ?? t('sweeps.form.submitHint', { count: plan?.viable ?? 0 })}
                </p>
              </PanelBody>
            </Panel>
          </aside>
        </div>
      </PageBody>
    </>
  )
}

/** On a start rejection, each combination's own reason (the common reason is at the top). */
function RejectedTrials({ failure }: { failure: CreateFailure }) {
  const { t } = useTranslation()
  const commonCodes = new Set(failure.issues.map((issue) => issue.code))
  const trials = failure.rejected
    .map((entry) => ({ entry, reasons: trialReasons(entry, commonCodes) }))
    .filter((item) => item.reasons.length > 0)
  if (trials.length === 0) return null
  return (
    <div className="mt-2 space-y-1" data-testid="sweep-rejected-trials">
      <p className="text-2xs font-semibold">{t('sweeps.form.rejectedTrials')}</p>
      <ul className="list-disc space-y-0.5 pl-4 text-2xs">
        {trials.map(({ entry, reasons }, index) => (
          <li key={index}>
            <span className="font-mono">{overridesText(entry.overrides ?? {})}</span>
            {': '}
            {reasons.join(' ')}
          </li>
        ))}
      </ul>
    </div>
  )
}

function overridesText(overrides: Record<string, unknown>): string {
  return Object.entries(overrides)
    .map(
      ([key, value]) =>
        `${key}=${typeof value === 'object' ? JSON.stringify(value) : String(value)}`,
    )
    .join(' · ')
}

function SweepPlanPanel({
  plan,
  error,
  pending,
}: {
  plan: SweepPlan | null
  error: string | null
  pending: boolean
}) {
  const { t } = useTranslation()
  const commonCodes = new Set(plan?.common_issues.map((issue) => issue.code))

  const columns: Column<SweepTrialPlan & { index: number }>[] = [
    {
      key: 'index',
      header: '#',
      cell: (row) => <span className="font-mono text-2xs text-ink-faint">{row.index}</span>,
    },
    {
      key: 'values',
      header: t('sweeps.configuration'),
      cell: (row) => (
        <span className="font-mono text-2xs text-ink">{overridesText(row.overrides)}</span>
      ),
    },
    {
      key: 'vram',
      header: t('sweeps.form.vram'),
      align: 'right',
      cell: (row) => (
        <span className="whitespace-nowrap font-mono text-2xs">
          {row.vram_mb === null ? '—' : formatVram(row.vram_mb)}
          {row.vram_capacity_mb !== null && (
            <span className="text-ink-faint"> / {formatVram(row.vram_capacity_mb)}</span>
          )}
        </span>
      ),
    },
    {
      key: 'duration',
      header: t('training.duration'),
      align: 'right',
      cell: (row) => (
        <span className="text-2xs">
          {row.duration_seconds === null ? '—' : formatDuration(row.duration_seconds)}
        </span>
      ),
    },
    {
      key: 'verdict',
      header: t('sweeps.form.verdict'),
      cell: (row) =>
        row.can_queue ? (
          <Badge tone="ok">{t('sweeps.form.trialOk')}</Badge>
        ) : (
          <div className="space-y-0.5">
            <Badge tone="danger">{t('sweeps.form.trialRejected')}</Badge>
            {/* The common reason is written once at the top of the panel; the row keeps only the
                reasons specific to this trial. */}
            {row.issues
              .filter((issue) => !commonCodes.has(issue.code))
              .map((issue) => (
                <p key={issue.code} className="text-2xs text-ink-muted">
                  {issueText(issue)}
                </p>
              ))}
          </div>
        ),
    },
  ]

  return (
    <Panel data-testid="sweep-plan">
      <PanelHeader
        title={t('sweeps.form.planTitle')}
        description={t('sweeps.form.planDescription')}
        actions={
          plan ? (
            <Badge tone={plan.viable === plan.requested ? 'ok' : plan.viable ? 'warn' : 'danger'}>
              {t('sweeps.form.planSummary', { viable: plan.viable, requested: plan.requested })}
            </Badge>
          ) : undefined
        }
      />
      <PanelBody className="space-y-3">
        {error ? (
          <Alert tone="danger">{error}</Alert>
        ) : !plan ? (
          <p className="text-xs text-ink-muted">
            {pending ? t('sweeps.form.planPending') : t('sweeps.form.planIdle')}
          </p>
        ) : (
          <>
            {plan.common_issues.length > 0 && (
              <Alert tone="danger" title={t('sweeps.form.planCommon')}>
                <ul className="list-disc space-y-0.5 pl-4">
                  {plan.common_issues.map((issue) => (
                    <li key={issue.code}>{issueText(issue)}</li>
                  ))}
                </ul>
              </Alert>
            )}
            <p className="text-2xs text-ink-muted">
              {plan.estimated_seconds !== null
                ? t('sweeps.form.planEstimate', {
                    duration: formatDuration(plan.estimated_seconds),
                    count: plan.estimated_trials,
                    viable: plan.viable,
                  })
                : t('sweeps.form.planNoEstimate')}
            </p>
            <DataTable
              columns={columns}
              rows={plan.trials.map((trial, index) => ({ ...trial, index: index + 1 }))}
              rowKey={(row) => String(row.index)}
            />
          </>
        )}
      </PanelBody>
    </Panel>
  )
}
