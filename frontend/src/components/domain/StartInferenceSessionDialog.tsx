import { Hourglass, Play } from 'lucide-react'
import { useMemo, useState } from 'react'
import { useTranslation } from 'react-i18next'
import { Link, useNavigate } from 'react-router-dom'
import { GpuDeviceSelect } from '@/components/domain/GpuDeviceSelect'
import {
  Alert,
  Badge,
  Button,
  CollapsiblePanel,
  Dialog,
  Field,
  Input,
  NumberField,
  SegmentedControl,
  Select,
  Slider,
  Switch,
  toast,
} from '@/components/ui'
import {
  useBaseModels,
  useCreateInferenceSession,
  useExports,
  useInferenceOptions,
  useInferenceSessions,
  useModels,
  useRegistry,
} from '@/hooks/queries'
import { ApiError } from '@/lib/api'
import { useAuthStore } from '@/store/auth'
import { formatBytes, formatDate, formatParamCount, formatPercent } from '@/lib/format'
import { engineKey } from '@/lib/inference'
import type {
  BaseModel,
  InferenceOptions,
  InferencePreset,
  InferenceEngineChoice,
  InferenceSessionConfig,
  InferenceWeights,
  Page,
  Uuid,
} from '@/lib/types'

type SourceKind = 'base_model' | 'model_version'

/** Kullanicinin dokundugu alanlar; gerisi hazir ayardan gelir. */
type ConfigPatch = Partial<InferenceSessionConfig>

const INFERENCE_ONLY_TASK = 'inference'
/** Birlestirilmis model ureten disa aktarimlar (sunucu `MERGED_TARGETS`). */
const MERGED_TARGETS = new Set(['merged-safetensors', 'vllm-ready'])
/** TensorRT-LLM'de karsiligi olmayan ayarlar (sunucu `TRTLLM_UNSUPPORTED`). */
const TRTLLM_UNSUPPORTED: ConfigPatch = {
  attention_backend: null,
  moe_backend: null,
  speculative_mtp_tokens: null,
  load_format: 'auto',
  tool_call_parser: null,
  enable_auto_tool_choice: false,
  async_scheduling: false,
  enforce_eager: false,
  language_model_only: false,
}

interface Props {
  open: boolean
  onClose: () => void
  projectId: Uuid | null | undefined
}

/**
 * Cikarim oturumu acma diyalogu.
 *
 * Motor ayarlari beyaz listelidir (sunucu `SessionConfig`): burada serbest
 * bayrak yazilamaz. Hazir ayar secilir, gerekirse birkac alan degistirilir.
 * transformers motorunda (Mac) bellek payi ve paralellik ayarlari uygulanmaz;
 * o alanlar gosterilmez.
 */
export function StartInferenceSessionDialog(props: Props) {
  if (!props.open) return null
  return <StartInferenceSessionForm {...props} />
}

function StartInferenceSessionForm({ onClose, projectId }: Props) {
  const { t } = useTranslation()
  const navigate = useNavigate()
  const create = useCreateInferenceSession()
  const { data: options } = useInferenceOptions()
  // Yerel model ekleme `catalog:manage` (operator, yonetici); baglanti yalnizca onlara.
  const canManageCatalog = useAuthStore((state) => state.can('catalog:manage', null))
  const engine = options?.engine ?? null
  const vllm = engine === 'vllm'

  const [name, setName] = useState('')
  const [sourceKind, setSourceKind] = useState<SourceKind>('base_model')
  const [baseModelId, setBaseModelId] = useState('')
  const [versionId, setVersionId] = useState('')
  const [weights, setWeights] = useState<InferenceWeights>('auto')
  const [engineChoice, setEngineChoice] = useState<InferenceEngineChoice>('auto')
  const [presetKey, setPresetKey] = useState('default')
  const [patch, setPatch] = useState<ConfigPatch>({})
  const [ttl, setTtl] = useState<number | null>(null)
  // Birden fazla GPU'lu makinede kart; null = Otomatik (en cok bos yeri olan kart).
  const [deviceIndex, setDeviceIndex] = useState<number | null>(null)
  const [error, setError] = useState<string | null>(null)

  const { data: sessions } = useInferenceSessions(projectId)
  const baseModels = useBaseModels({ modality: 'text', limit: 100 })
  const servable = useMemo(
    () => servableModels(baseModels.data, options),
    [baseModels.data, options],
  )
  const { data: models } = useModels({ project_id: projectId ?? undefined, limit: 200 })
  const { data: registry } = useRegistry({
    project_id: projectId ?? undefined,
    include_mock: false,
    limit: 200,
  })
  const causalModels = useMemo(
    () =>
      new Set(
        (models?.items ?? [])
          .filter(
            (model) =>
              (options?.servable_tasks ?? []).includes(model.task_type) &&
              model.task_type !== INFERENCE_ONLY_TASK,
          )
          .map((model) => model.id),
      ),
    [models, options],
  )
  const versions = (registry?.items ?? []).filter(
    (version) => version.status !== 'archived' && causalModels.has(version.fine_tuned_model_id),
  )

  const presets = options?.presets ?? []
  const preset = presets.find((item) => item.key === presetKey) ?? presets[0]
  const config: InferenceSessionConfig | null = preset ? { ...preset.config, ...patch } : null
  const selectedBase = servable.find((model) => model.id === baseModelId)
  const presetModelMismatch = Boolean(
    preset?.base_model_hf_id &&
    sourceKind === 'base_model' &&
    selectedBase &&
    selectedBase.hf_id !== preset.base_model_hf_id,
  )
  const inferenceOnly = Boolean(selectedBase?.task_types.includes(INFERENCE_ONLY_TASK))
  // Yerel GGUF modeli yalnizca llama.cpp ile acilir; bellek payini sunucu
  // dosya + KV tahmininden hesaplar, vLLM ayarlari uygulanmaz.
  const gguf = sourceKind === 'base_model' && selectedBase?.weights_format === 'gguf'
  const llamacpp = (options?.engines ?? []).includes('llama.cpp')
  const vllmForm = vllm && !gguf
  // Gomme / yeniden siralama modeli: sunucu `pooling` motorunu secer
  // (services/inference.pooling_mode ile ayni kural).
  const selectedVersion = versions.find((version) => version.id === versionId)
  const selectedTasks =
    sourceKind === 'base_model'
      ? (selectedBase?.task_types ?? [])
      : [
          (models?.items ?? []).find((model) => model.id === selectedVersion?.fine_tuned_model_id)
            ?.task_type ?? '',
        ]
  const poolingChoice = isPoolingModel(selectedTasks, options?.servable_tasks ?? [])
  // Birlestirilmis disa aktarim yalnizca LoRA versiyonundan alinir; varsa
  // secim gosterilir, yoksa oturum taban + LoRA ile acilir.
  const weightsApply = sourceKind === 'model_version' && Boolean(versionId) && !poolingChoice
  const exports = useExports(
    { model_version_id: versionId, status: 'completed', limit: 50 },
    { enabled: weightsApply },
  )
  const mergedExport = (exports.data?.items ?? []).find((job) => MERGED_TARGETS.has(job.target))
  const weightsSent: InferenceWeights = weightsApply && mergedExport ? weights : 'auto'
  // TensorRT-LLM yalnizca imaji GPU dugumunde varsa secilebilir.
  const offersTrt = (options?.engines ?? []).includes('tensorrt-llm') && !poolingChoice && !gguf
  const trt = offersTrt && engineChoice === 'tensorrt-llm'
  const ttlMinutes = ttl ?? options?.default_ttl_minutes ?? 120
  const maxTtl = options?.max_ttl_minutes ?? 1440

  // Bellek payi: acik oturumlarin payi dusulur; birlesik bellekte toplam tavan var.
  // Birden fazla kartta pay secilen kartin bellegine gore; Otomatik secimde
  // sunucunun ust alanlari en cok bos yeri olan karta aittir.
  const cards = options?.devices ?? []
  const card = deviceIndex === null ? undefined : cards.find((item) => item.index === deviceIndex)
  const fractions = card ?? options
  const cap = options?.memory_fraction_cap ?? 0.9
  const resident = fractions?.resident_fraction ?? 0
  // Coklu yuvada (bellek defteri) kosan islerin ayirdigi bellek de dusulur:
  // oturum, islerle birlikte is butcesine sigmali.
  const jobsReserved = fractions?.jobs_reserved_fraction ?? 0
  const budget = fractions?.memory_budget_fraction ?? null
  const room = Math.max(0, (budget == null ? cap : Math.min(cap, budget - jobsReserved)) - resident)
  const share = config?.gpu_memory_utilization ?? 0
  const overbooked = vllmForm && share > room + 1e-9
  const jobLeft = (budget ?? 1) - resident - share - jobsReserved

  const source =
    sourceKind === 'base_model'
      ? baseModelId
        ? { base_model_id: baseModelId }
        : null
      : versionId
        ? { model_version_id: versionId }
        : null
  // Ayni model zaten acik (kuyrukta, yukleniyor ya da hazir) bir oturumdaysa:
  // ikinci kopya bellegi iki kat harcar. vLLM'de tek oturum zaten eszamanli
  // isteklere hizmet eder; Mac'te iki kopya ayni GPU'yu paylasir.
  const sameModel = (sessions?.items ?? []).filter(
    (row) =>
      ['queued', 'starting', 'ready'].includes(row.status) &&
      (sourceKind === 'base_model'
        ? Boolean(baseModelId) && row.base_model_id === baseModelId
        : Boolean(versionId) && row.model_version_id === versionId),
  )
  const canSubmit =
    Boolean(options?.supported && projectId && source && config) &&
    name.trim().length >= 2 &&
    !overbooked &&
    !(inferenceOnly && !vllm && !gguf) &&
    !(gguf && !llamacpp)

  function set<K extends keyof InferenceSessionConfig>(key: K, value: InferenceSessionConfig[K]) {
    setPatch((current) => ({ ...current, [key]: value }))
  }

  function pickEngine(choice: InferenceEngineChoice) {
    setEngineChoice(choice)
    // Karsiligi olmayan vLLM ayarlari varsayilana doner: sunucu degistirilmis
    // olanla TensorRT-LLM oturumu acmaz.
    if (choice === 'tensorrt-llm') setPatch((current) => ({ ...current, ...TRTLLM_UNSUPPORTED }))
  }

  function pickPreset(key: string) {
    setPresetKey(key)
    setPatch({})
    const chosen = presets.find((item) => item.key === key)
    // Hazir ayar belirli bir model icinse ve katalogda varsa onu sec.
    if (chosen?.base_model_hf_id) {
      const match = servable.find((model) => model.hf_id === chosen.base_model_hf_id)
      if (match) {
        setSourceKind('base_model')
        setBaseModelId(match.id)
      }
    }
  }

  async function submit(open: boolean) {
    if (!source || !config || !projectId) return
    setError(null)
    try {
      const created = await create.mutateAsync({
        project_id: projectId,
        name: name.trim(),
        ...source,
        preset: preset?.key,
        config: configToSend(config, patch),
        ttl_minutes: ttlMinutes,
        ...(weightsSent === 'auto' ? {} : { weights: weightsSent }),
        ...(offersTrt && engineChoice !== 'auto' ? { engine: engineChoice } : {}),
        ...(deviceIndex !== null && cards.length > 1 ? { device_index: deviceIndex } : {}),
      })
      const raised =
        vllm && created.memory_fraction > share + 1e-9
          ? t('inference.form.shareRaised', { share: formatPercent(created.memory_fraction, 0) })
          : null
      const hint = [raised, open ? null : t('inference.form.preparedHint')].filter(Boolean)
      toast('ok', t('inference.form.started'), hint.length > 0 ? hint.join(' ') : undefined)
      onClose()
      // "Hazirla": oturum arka planda yuklenir, kullanici listede kalir.
      if (open) navigate(`/app/inference/${created.id}`)
    } catch (exception) {
      setError(exception instanceof ApiError ? exception.message : t('errors.unknown'))
    }
  }

  return (
    <Dialog
      open
      size="lg"
      onClose={onClose}
      title={t('inference.form.title')}
      description={t('inference.form.description')}
      footer={
        <>
          <Button variant="ghost" onClick={onClose}>
            {t('app.cancel')}
          </Button>
          <Button
            variant="secondary"
            disabled={!canSubmit}
            loading={create.isPending}
            onClick={() => void submit(false)}
          >
            <Hourglass className="h-3.5 w-3.5" aria-hidden />
            {t('inference.form.prepare')}
          </Button>
          <Button
            variant="primary"
            disabled={!canSubmit}
            loading={create.isPending}
            onClick={() => void submit(true)}
          >
            <Play className="h-3.5 w-3.5" aria-hidden />
            {t('inference.form.submit')}
          </Button>
        </>
      }
    >
      <div className="space-y-4">
        {error && <Alert tone="danger">{error}</Alert>}
        {sameModel.length > 0 && (
          <Alert tone="warn" title={t('inference.form.sameModel')}>
            <p>{t('inference.form.sameModelHint')}</p>
            <ul className="mt-1 space-y-0.5">
              {sameModel.map((row) => (
                <li key={row.id}>
                  <Link
                    to={`/app/inference/${row.id}`}
                    onClick={onClose}
                    className="font-medium text-signal hover:underline"
                  >
                    {row.name}
                  </Link>{' '}
                  · {t(`inference.statuses.${row.status}` as never)}
                </li>
              ))}
            </ul>
          </Alert>
        )}
        {options && !options.supported && (
          <Alert tone="warn" title={t('inference.unsupported')}>
            {t('inference.unsupportedReason')}
          </Alert>
        )}

        <Field label={t('inference.form.name')} required>
          <Input
            value={name}
            onChange={(event) => setName(event.target.value)}
            placeholder={t('inference.form.namePlaceholder')}
            maxLength={160}
          />
        </Field>

        <Field label={t('inference.form.source')}>
          <SegmentedControl
            aria-label={t('inference.form.source')}
            size="sm"
            value={sourceKind}
            onValueChange={setSourceKind}
            options={[
              { value: 'base_model', label: t('inference.form.sources.base_model') },
              { value: 'model_version', label: t('inference.form.sources.model_version') },
            ]}
          />
        </Field>

        {sourceKind === 'base_model' && canManageCatalog && (
          <p className="-mt-1 text-2xs text-ink-muted">
            <Link
              to="/app/hardware?local=1"
              className="text-signal hover:underline"
              onClick={onClose}
            >
              {t('inference.form.addLocalModel')}
            </Link>
          </p>
        )}
        {sourceKind === 'base_model' ? (
          servable.length === 0 && baseModels.isSuccess ? (
            <Alert tone="info">{t('inference.form.noBaseModels')}</Alert>
          ) : (
            <Field label={t('inference.form.baseModel')} required>
              <Select
                value={baseModelId}
                onChange={(event) => setBaseModelId(event.target.value)}
                searchable
              >
                <option value="">—</option>
                {servable.map((model) => (
                  <option key={model.id} value={model.id}>
                    {`${model.display_name} · ${formatParamCount(model.param_count)}${
                      model.weights_format === 'gguf'
                        ? ` · GGUF${model.weights_quantization ? ` ${model.weights_quantization}` : ''}`
                        : model.task_types.includes(INFERENCE_ONLY_TASK)
                          ? ` · ${t('inference.form.inferenceOnly')}`
                          : ''
                    }`}
                  </option>
                ))}
              </Select>
            </Field>
          )
        ) : versions.length === 0 ? (
          <Alert tone="info">{t('inference.form.noVersions')}</Alert>
        ) : (
          <Field
            label={t('inference.form.modelVersion')}
            required
            hint={t('inference.form.versionHint')}
          >
            <Select
              value={versionId}
              onChange={(event) => {
                setVersionId(event.target.value)
                setWeights('auto')
              }}
            >
              <option value="">—</option>
              {versions.map((version) => (
                <option key={version.id} value={version.id}>
                  {`${version.model_name ?? '—'} v${version.version_no} · ${t(
                    `models.statuses.${version.status}` as never,
                  )}`}
                </option>
              ))}
            </Select>
          </Field>
        )}

        {weightsApply &&
          (mergedExport ? (
            <Field
              label={t('inference.form.weights')}
              hint={t('inference.form.weightsMergedReady', {
                target: t(`exports.targets.${mergedExport.target}` as never),
                date: formatDate(mergedExport.finished_at ?? mergedExport.created_at),
              })}
            >
              <SegmentedControl
                aria-label={t('inference.form.weights')}
                size="sm"
                value={weights}
                onValueChange={setWeights}
                options={(['auto', 'merged', 'adapter'] as const).map((value) => ({
                  value,
                  label: t(`inference.form.weightChoices.${value}`),
                }))}
              />
            </Field>
          ) : (
            exports.isSuccess && (
              <p className="text-2xs text-ink-muted">
                {t('inference.form.weightsNoMerged')}{' '}
                <Link
                  to={`/app/models/versions/${versionId}`}
                  className="text-signal hover:underline"
                  onClick={onClose}
                >
                  {t('inference.form.weightsOpenVersion')}
                </Link>
              </p>
            )
          ))}

        {offersTrt && (
          <Field label={t('inference.form.engine')} hint={t('inference.form.engineHint')}>
            <SegmentedControl
              aria-label={t('inference.form.engine')}
              size="sm"
              value={engineChoice}
              onValueChange={pickEngine}
              options={(['auto', 'vllm', 'tensorrt-llm'] as const).map((value) => ({
                value,
                label: t(`inference.form.engineChoices.${value}`),
              }))}
            />
          </Field>
        )}
        {trt && <Alert tone="info">{t('inference.form.engineTrtNote')}</Alert>}
        <GpuDeviceSelect
          devices={cards}
          value={deviceIndex}
          onChange={setDeviceIndex}
          hint={t('gpuDevices.sessionHint')}
        />

        {inferenceOnly && !vllm && !gguf && (
          <Alert tone="warn">{t('inference.form.inferenceOnlyHint')}</Alert>
        )}
        {gguf &&
          (llamacpp ? (
            <div data-testid="gguf-note">
              <Alert tone="info">
                {t('inference.form.ggufNote', {
                  size: formatBytes(selectedBase?.weights_bytes ?? 0),
                  quantization: selectedBase?.weights_quantization ?? 'GGUF',
                })}
              </Alert>
            </div>
          ) : (
            <div data-testid="gguf-unavailable">
              <Alert tone="warn">
                {t(vllm ? 'inference.form.ggufNoImage' : 'inference.form.ggufNoBinary')}
              </Alert>
            </div>
          ))}

        {vllmForm && presets.length > 0 && (
          <Field
            label={t('inference.form.preset')}
            hint={
              preset?.source
                ? t('inference.form.presetSource', { source: preset.source })
                : undefined
            }
          >
            <Select value={preset?.key ?? ''} onChange={(event) => pickPreset(event.target.value)}>
              {presets.map((item) => (
                <option key={item.key} value={item.key}>
                  {presetLabel(item, t)}
                </option>
              ))}
            </Select>
          </Field>
        )}
        {presetModelMismatch && preset?.base_model_hf_id && (
          <Alert tone="warn">
            {t('inference.form.presetModel', { model: preset.base_model_hf_id })}
          </Alert>
        )}

        {poolingChoice ? (
          <Alert tone="info">{t('inference.form.poolingNote')}</Alert>
        ) : (
          !vllm &&
          !gguf &&
          engine && <Alert tone="info">{t('inference.form.transformersNote')}</Alert>
        )}

        {config && (
          <div className="grid gap-3 sm:grid-cols-2">
            <Field
              label={t('inference.form.maxModelLen')}
              hint={t('inference.form.maxModelLenHint')}
            >
              <NumberField
                value={config.max_model_len}
                onValueChange={(value) => set('max_model_len', value)}
                min={256}
                max={1_048_576}
                step={1024}
                aria-label={t('inference.form.maxModelLen')}
              />
            </Field>
            <Field
              label={t('inference.form.ttl')}
              hint={t('inference.form.ttlHint', { max: maxTtl })}
            >
              <NumberField
                value={ttlMinutes}
                onValueChange={setTtl}
                min={5}
                max={maxTtl}
                step={15}
                aria-label={t('inference.form.ttl')}
              />
            </Field>
            {vllmForm && (
              <>
                <Field
                  label={t('inference.form.memoryShare')}
                  className="sm:col-span-2"
                  error={
                    overbooked
                      ? jobsReserved > 0
                        ? t('inference.form.memoryOverbookedJobs', {
                            room: formatPercent(room, 0),
                            jobs: formatPercent(jobsReserved, 0),
                          })
                        : t('inference.form.memoryOverbooked', {
                            room: formatPercent(room, 0),
                            cap: formatPercent(cap, 0),
                          })
                      : undefined
                  }
                  hint={t('inference.form.memoryShareHint', {
                    left: formatPercent(Math.max(0, jobLeft), 0),
                    min: formatPercent(options?.min_job_fraction ?? 0.15, 0),
                  })}
                >
                  <Slider
                    value={share}
                    onValueChange={(value) => set('gpu_memory_utilization', value)}
                    min={0.05}
                    max={0.95}
                    step={0.05}
                    aria-label={t('inference.form.memoryShare')}
                    format={(value) => formatPercent(value, 0)}
                  />
                </Field>
                <Field
                  label={t('inference.form.kvCacheDtype')}
                  hint={t('inference.form.kvCacheDtypeHint')}
                >
                  <Select
                    value={config.kv_cache_dtype}
                    onChange={(event) =>
                      set(
                        'kv_cache_dtype',
                        event.target.value as InferenceSessionConfig['kv_cache_dtype'],
                      )
                    }
                  >
                    <option value="auto">{t('inference.form.auto')}</option>
                    <option value="fp8">fp8</option>
                  </Select>
                </Field>
              </>
            )}
            {(vllmForm || gguf) && (
              <Field
                label={t('inference.form.maxNumSeqs')}
                hint={t('inference.form.maxNumSeqsHint')}
              >
                <NumberField
                  value={config.max_num_seqs}
                  onValueChange={(value) => set('max_num_seqs', value)}
                  min={1}
                  max={256}
                  aria-label={t('inference.form.maxNumSeqs')}
                />
              </Field>
            )}
            {!gguf && (
              <Field label={t('inference.form.dtype')} hint={t('inference.form.dtypeHint')}>
                <Select
                  value={config.dtype}
                  onChange={(event) =>
                    set('dtype', event.target.value as InferenceSessionConfig['dtype'])
                  }
                >
                  <option value="auto">{t('inference.form.auto')}</option>
                  {(['bfloat16', 'float16'] as const).map((dtype) => (
                    <option key={dtype} value={dtype}>
                      {dtype}
                    </option>
                  ))}
                </Select>
              </Field>
            )}
          </div>
        )}

        {config && !gguf && (
          <CollapsiblePanel
            title={t('inference.form.advanced')}
            description={t('inference.form.advancedHint')}
          >
            <div className="space-y-3 p-4">
              <Switch
                checked={config.trust_remote_code}
                onChange={(event) => set('trust_remote_code', event.target.checked)}
                label={t('inference.form.trustRemoteCode')}
                description={t('inference.form.trustRemoteCodeHint')}
              />
              {vllm && (
                <>
                  <Switch
                    checked={config.enable_prefix_caching}
                    onChange={(event) => set('enable_prefix_caching', event.target.checked)}
                    label={t('inference.form.prefixCaching')}
                    description={t('inference.form.prefixCachingHint')}
                  />
                  <Switch
                    checked={config.enable_chunked_prefill}
                    onChange={(event) => set('enable_chunked_prefill', event.target.checked)}
                    label={t('inference.form.chunkedPrefill')}
                    description={t('inference.form.chunkedPrefillHint')}
                  />
                  {!trt && (
                    <>
                      <Switch
                        checked={config.language_model_only}
                        onChange={(event) => set('language_model_only', event.target.checked)}
                        label={t('inference.form.languageModelOnly')}
                        description={t('inference.form.languageModelOnlyHint')}
                      />
                      <Switch
                        checked={config.enforce_eager}
                        onChange={(event) => set('enforce_eager', event.target.checked)}
                        label={t('inference.form.enforceEager')}
                        description={t('inference.form.enforceEagerHint')}
                      />
                      <div className="grid gap-3 sm:grid-cols-2">
                        <Field
                          label={t('inference.form.attentionBackend')}
                          hint={t('inference.form.attentionBackendHint')}
                        >
                          <NullableSelect
                            value={config.attention_backend}
                            choices={['flashinfer', 'flash_attn', 'triton_attn']}
                            onChange={(value) =>
                              set(
                                'attention_backend',
                                value as InferenceSessionConfig['attention_backend'],
                              )
                            }
                          />
                        </Field>
                        <Field
                          label={t('inference.form.moeBackend')}
                          hint={t('inference.form.moeBackendHint')}
                        >
                          <NullableSelect
                            value={config.moe_backend}
                            choices={['marlin', 'triton', 'cutlass', 'flashinfer']}
                            onChange={(value) =>
                              set('moe_backend', value as InferenceSessionConfig['moe_backend'])
                            }
                          />
                        </Field>
                        <Field
                          label={t('inference.form.reasoningParser')}
                          hint={t('inference.form.reasoningParserHint')}
                        >
                          <NullableSelect
                            value={config.reasoning_parser}
                            choices={['qwen3', 'deepseek_r1']}
                            onChange={(value) =>
                              set(
                                'reasoning_parser',
                                value as InferenceSessionConfig['reasoning_parser'],
                              )
                            }
                          />
                        </Field>
                        <Field
                          label={t('inference.form.toolCallParser')}
                          hint={t('inference.form.toolCallParserHint')}
                        >
                          <NullableSelect
                            value={config.tool_call_parser}
                            choices={['qwen3_xml', 'hermes', 'llama3_json', 'mistral']}
                            onChange={(value) => {
                              set(
                                'tool_call_parser',
                                value as InferenceSessionConfig['tool_call_parser'],
                              )
                              if (!value) set('enable_auto_tool_choice', false)
                            }}
                          />
                        </Field>
                      </div>
                      <Switch
                        checked={config.enable_auto_tool_choice}
                        disabled={!config.tool_call_parser}
                        onChange={(event) => set('enable_auto_tool_choice', event.target.checked)}
                        label={t('inference.form.autoToolChoice')}
                        description={t('inference.form.autoToolChoiceHint')}
                      />
                    </>
                  )}
                  {/* TensorRT-LLM de dusunme ayiricisini alir (`--reasoning_parser`);
                      diger vLLM ayarlari onda yoktur. */}
                  {trt && (
                    <Field
                      label={t('inference.form.reasoningParser')}
                      hint={t('inference.form.reasoningParserHint')}
                    >
                      <NullableSelect
                        value={config.reasoning_parser}
                        choices={['qwen3', 'deepseek_r1']}
                        onChange={(value) =>
                          set(
                            'reasoning_parser',
                            value as InferenceSessionConfig['reasoning_parser'],
                          )
                        }
                      />
                    </Field>
                  )}
                </>
              )}
            </div>
          </CollapsiblePanel>
        )}

        <p className="text-2xs text-ink-faint">
          <Link to="/app/docs/cikarim" className="text-signal hover:underline" onClick={onClose}>
            {t('docs.readMore')}
          </Link>
        </p>

        {options && (
          <div className="flex flex-wrap items-center gap-2 text-2xs text-ink-muted">
            <Badge tone="outline">
              {t(`inference.engines.${engineKey(options.engine ?? 'none')}` as never)}
            </Badge>
            {/* Bellek payi yalnizca vLLM'de uygulanir; Mac de birlesik bellek
                bildirir ama transformers motoru pay ayirmaz. */}
            {vllm && (
              <span>
                {options.unified_memory
                  ? t('inference.memory.unified')
                  : t('inference.memory.discrete')}
              </span>
            )}
          </div>
        )}
      </div>
    </Dialog>
  )
}

function NullableSelect({
  value,
  choices,
  onChange,
}: {
  value: string | null
  choices: string[]
  onChange: (value: string | null) => void
}) {
  const { t } = useTranslation()
  return (
    <Select value={value ?? ''} onChange={(event) => onChange(event.target.value || null)}>
      <option value="">{t('inference.form.auto')}</option>
      {choices.map((choice) => (
        <option key={choice} value={choice}>
          {choice}
        </option>
      ))}
    </Select>
  )
}

/** Hazir ayarin okunur adi; cevirisi olmayan yeni ayar anahtariyla gorunur. */
function presetLabel(preset: InferencePreset, t: (key: never, options: never) => unknown): string {
  return String(
    t(`inference.form.presets.${preset.key}` as never, { defaultValue: preset.key } as never),
  )
}

/**
 * Kaydiriciya dokunulmadiysa bellek payi gonderilmez: sunucu hazir ayarin
 * payini alir ve model daha fazlasini gerektiriyorsa yukseltir. Elle secilen
 * pay oldugu gibi gider; yetmiyorsa sunucu gereken payla reddeder.
 */
function configToSend(
  config: InferenceSessionConfig,
  patch: ConfigPatch,
): Partial<InferenceSessionConfig> {
  if (patch.gpu_memory_utilization !== undefined) return config
  const sent: Partial<InferenceSessionConfig> = { ...config }
  delete sent.gpu_memory_utilization
  return sent
}

const POOLING_TASKS = new Set(['embedding', 'reranking'])

/** Metin uretmeyen gomme/yeniden siralama modeli mi (metin ureten gorev yoksa). */
function isPoolingModel(tasks: string[], servableTasks: string[]): boolean {
  const generative = servableTasks.filter(
    (task) => !POOLING_TASKS.has(task) && task !== INFERENCE_ONLY_TASK,
  )
  return (
    tasks.some((task) => POOLING_TASKS.has(task)) &&
    !tasks.some((task) => generative.includes(task))
  )
}

/** Oturumda sunulabilen taban modeller (metin ureten, yalnizca cikarim, gomme). */
function servableModels(
  page: Page<BaseModel> | undefined,
  options: InferenceOptions | undefined,
): BaseModel[] {
  const tasks = new Set(options?.servable_tasks ?? [])
  const items = Array.isArray(page?.items) ? page.items : []
  return items.filter((model) => model.task_types.some((task) => tasks.has(task)))
}
