import { Check, Cpu, Download, Gauge, HardDrive, ShieldCheck, X } from 'lucide-react'
import { useEffect, useMemo, useState, type ReactNode } from 'react'
import { useTranslation } from 'react-i18next'
import { useNavigate, useSearchParams } from 'react-router-dom'
import { PageError } from '@/components/domain/PageError'
import { PageBody, PageHeader } from '@/components/layout/AppShell'
import { ImportHubModelDialog } from '@/components/domain/ImportHubModelDialog'
import { LocalModelsDialog } from '@/components/domain/LocalModelsDialog'
import { useAuthStore } from '@/store/auth'
import {
  Alert,
  Badge,
  Checkbox,
  Code,
  EmptyState,
  Button,
  Field,
  Input,
  LoadingPanel,
  NumberField,
  Panel,
  PanelBody,
  PanelHeader,
  Progress,
  Select,
  Stat,
} from '@/components/ui'
import {
  DataTable,
  KeyValue,
  Pagination,
  Tabs,
  usePagedRows,
  type Column,
} from '@/components/ui/table'
import {
  useBaseModels,
  useCapacity,
  useCompatibilityMatrix,
  useActiveHardware,
  useDetectedHardware,
  useExportQuantizations,
  useHardwareProfiles,
  useHostMetrics,
  useMakeOrBuy,
  useTrainingQuantizations,
} from '@/hooks/queries'
import {
  formatBytes,
  formatDecimal,
  formatNumber,
  formatParamCount,
  formatPercent,
  formatRate,
  formatVram,
} from '@/lib/format'
import type {
  CapacityBlocker,
  CapacityRequest,
  CapacityZone,
  ExportQuantizationSpec,
  HardwareProfile,
  MakeOrBuyComparison,
  MeasuredGpu as MeasuredGpuType,
  ModelCompatibilityRow,
  QuantizationMatrixRow,
  TrainingQuantizationSpec,
} from '@/lib/types'
import { capacityVerdict } from '@/lib/capacity'
import { newTrainingLink } from '@/lib/trainingForm'
import {
  capacityBlockerText,
  hardwareNotes,
  hardwareProfileName,
  quantizationLevel,
  quantizationText,
} from '@/lib/serverText'

const ZONE_TONE: Record<CapacityZone, 'ok' | 'warn' | 'danger'> = {
  green: 'ok',
  yellow: 'warn',
  red: 'danger',
}

const CUSTOM_KEY = '__custom__'
const DETECTED_KEY = '__detected__'
const MANUAL_MODEL = '__manual__'

function ZoneBadge({ zone }: { zone: CapacityZone }) {
  const { t } = useTranslation()
  return <Badge tone={ZONE_TONE[zone]}>{t(`hardware.zones.${zone}`)}</Badge>
}

/**
 * Memory zone and support status are SEPARATE badges: an incompatibility (e.g.
 * 4-bit not being available on this hardware) is not written as "Kapasiteyi asiyor".
 */
function CapacityBadges(props: {
  zone: CapacityZone
  utilization: number
  blockers: CapacityBlocker[]
}) {
  const { t } = useTranslation()
  const verdict = capacityVerdict(props)
  return (
    <span className="flex flex-wrap items-center justify-end gap-1.5">
      {verdict.unsupported && (
        <Badge tone="warn" title={t('insights.hardware.unsupportedHint')}>
          {t('insights.hardware.unsupported')}
        </Badge>
      )}
      <ZoneBadge zone={verdict.zone} />
    </span>
  )
}

/**
 * Default training quantization from the active device's catalog.
 *
 * It used to be a fixed `4bit-nf4`: not in the MPS catalog, the picker showed "—"
 * and, because of the bitsandbytes block, the server said "Egitilemez" at 2.9%
 * occupancy (BUG-ui-16). Priority: the one recommended for 8 GB, then the first
 * option that does not need a pre-quantized base.
 */
function defaultTrainingQuantization(
  catalog: TrainingQuantizationSpec[],
  usableMemoryMb?: number | null,
  paramCount?: number | null,
): string {
  const usable = catalog.filter((spec) => !spec.requires_prequantized)
  // If the model fits comfortably on this card in bf16 (weights take less than half of
  // the usable memory), the default is bf16: on the 128 GB Spark, 4-bit is not
  // recommended for 7B. Every machine used to get "8 GB icin onerilen" (4-bit).
  const bf16 = usable.find((spec) => spec.key === 'none-bf16' || spec.key === 'none')
  if (bf16 && usableMemoryMb && paramCount && paramCount * 2 < usableMemoryMb * 1024 * 1024 * 0.5) {
    return bf16.key
  }
  return (
    usable.find((spec) => spec.recommended_for_8gb)?.key ?? usable[0]?.key ?? catalog[0]?.key ?? ''
  )
}

/** A measured GPU; an unmeasured field is not shown (no 0 or made-up value is written). */
function MeasuredGpu({ gpu }: { gpu: MeasuredGpuType }) {
  const { t } = useTranslation()
  const items = [
    gpu.memory_total_mb != null && {
      label: gpu.unified_memory
        ? t('hardware.measured.gpuUnifiedMemory')
        : t('infrastructure.vram'),
      value:
        gpu.memory_used_mb != null
          ? `${formatVram(gpu.memory_used_mb)} / ${formatVram(gpu.memory_total_mb)}`
          : formatVram(gpu.memory_total_mb),
    },
    gpu.count != null &&
      gpu.count > 1 && { label: t('hardware.measured.gpuCount'), value: gpu.count },
    gpu.compute_capability && {
      label: t('hardware.measured.computeCapability'),
      value: gpu.compute_capability,
    },
    gpu.driver_version && { label: t('infrastructure.driver'), value: gpu.driver_version },
    gpu.cuda_version && { label: t('infrastructure.cuda'), value: gpu.cuda_version },
    gpu.utilization_percent != null && {
      label: t('infrastructure.utilization'),
      value: formatPercent(gpu.utilization_percent / 100, 0),
    },
    gpu.temperature_c != null && {
      label: t('infrastructure.temperature'),
      value: `${formatNumber(Math.round(gpu.temperature_c))} °C`,
    },
    gpu.power_watts != null && {
      label: t('infrastructure.power'),
      value: `${formatDecimal(gpu.power_watts, 1)} W`,
    },
  ].filter(Boolean) as Array<{ label: string; value: ReactNode }>
  return (
    <div className="rounded-sm border border-line bg-surface-sunken px-2.5 py-2">
      <div className="flex flex-wrap items-center justify-between gap-1.5">
        <span className="text-xs font-medium text-ink">{gpu.name ?? '—'}</span>
        <Badge tone="outline">
          {gpu.source === 'worker'
            ? t('hardware.measured.gpuSourceWorker')
            : t('hardware.measured.gpuSourceAgent')}
        </Badge>
      </div>
      <KeyValue columns={2} items={items} />
    </div>
  )
}

function BlockerList({ blockers }: { blockers: CapacityBlocker[] }) {
  const { t } = useTranslation()
  if (blockers.length === 0) return null
  return (
    <ul className="space-y-1.5">
      {blockers.map((blocker) => (
        <li
          key={`${blocker.code}-${blocker.message}`}
          className="flex gap-2 text-xs leading-relaxed"
        >
          <Badge tone={blocker.severity === 'error' ? 'danger' : 'warn'}>
            {t(`hardware.severities.${blocker.severity}`)}
          </Badge>
          <span className="text-ink-muted">{capacityBlockerText(blocker)}</span>
        </li>
      ))}
    </ul>
  )
}

function CapabilityRow({ label, enabled }: { label: string; enabled: boolean }) {
  return (
    <div className="flex items-center gap-1.5 text-xs">
      {enabled ? (
        <Check className="h-3.5 w-3.5 text-ok" aria-hidden />
      ) : (
        <X className="h-3.5 w-3.5 text-ink-faint" aria-hidden />
      )}
      <span className={enabled ? 'text-ink' : 'text-ink-faint line-through'}>{label}</span>
    </div>
  )
}

export default function HardwarePage() {
  const { t } = useTranslation()
  const navigate = useNavigate()
  const [tab, setTab] = useState('capacity')

  const {
    data: profiles,
    isLoading: profilesLoading,
    error: profilesError,
    refetch: refetchProfiles,
  } = useHardwareProfiles()
  const { data: detected, isFetched: detectionFetched } = useDetectedHardware()
  const { data: active, isFetched: activeFetched } = useActiveHardware()
  // Without a measurement the platform plans jobs with the installation's profile
  // (DEFAULT_HARDWARE_PROFILE); the page starts there too, not on the 8 GB assumption.
  const configuredKey = !detected && active?.source === 'configured' ? active.profile.key : null
  const { data: metrics } = useHostMetrics()
  const { data: models } = useBaseModels({ page_size: 100 })
  // Write permission on the catalog belongs to admin: the model list affects all projects.
  // Adding a model to the catalog needs `catalog:manage` (operator, admin).
  const isAdmin = useAuthStore((state) => state.can('catalog:manage', null))
  const [importOpen, setImportOpen] = useState(false)
  // `?local=1`: another page (the session form) opens the local model dialog.
  const [searchParams, setSearchParams] = useSearchParams()
  const localOpen = isAdmin && searchParams.get('local') === '1'
  const setLocalOpen = (open: boolean) =>
    setSearchParams(
      (params) => {
        if (open) params.set('local', '1')
        else params.delete('local')
        return params
      },
      { replace: true },
    )

  // The initial selection is NOT a FIXED card. When the measured hardware
  // arrives it switches to it; without a measurement it switches to the
  // installation's configured profile, and without that the fallback profile stays
  // selected and shows in the list as "not measured - assumed".
  const [profileKey, setProfileKey] = useState('fallback-8gb')

  // Switch to the starting profile unless the user picked another one. Runs once:
  // not to take the choice away from the user, but to give the right starting point.
  const [movedToStart, setMovedToStart] = useState(false)
  useEffect(() => {
    if (movedToStart || profileKey !== 'fallback-8gb') return
    if (detected) {
      setProfileKey(DETECTED_KEY)
      setMovedToStart(true)
    } else if (configuredKey) {
      setProfileKey(configuredKey)
      setMovedToStart(true)
    }
  }, [detected, configuredKey, profileKey, movedToStart])
  const [custom, setCustom] = useState({
    name: 'Custom',
    backend: 'cuda' as CapacityRequest['custom_hardware'] extends null | undefined
      ? never
      : 'cuda' | 'mps' | 'rocm' | 'cpu',
    accelerator_memory_mb: 16384,
    system_ram_mb: 32768,
    cpu_cores: 8,
    unified_memory: false,
  })

  const [baseModelId, setBaseModelId] = useState<string>('')
  const [seqLength, setSeqLength] = useState(1024)
  const [batchSize, setBatchSize] = useState(1)
  const [loraR, setLoraR] = useState(16)
  // Empty = the user did not choose; the choice is derived from the active device's catalog.
  const [quantizationChoice, setQuantizationChoice] = useState('')
  const [inferenceQuantization, setInferenceQuantization] = useState('Q4_K_M')
  const [contextTokens, setContextTokens] = useState(4096)

  const modelRows = models?.items ?? []
  // A model not in the catalog: its shape is entered by hand (the server accepted
  // the `param_count`... fields; there was no UI for them).
  const manualModel = baseModelId === MANUAL_MODEL
  const [shape, setShape] = useState({
    param_count_b: 7,
    hidden_size: 4096,
    num_layers: 32,
    num_attention_heads: 32,
    num_key_value_heads: 8,
    vocab_size: 32000,
    context_length: 8192,
  })
  const effectiveModelId = manualModel ? '' : baseModelId || modelRows[0]?.id || ''
  const selectedCatalogModel = modelRows.find((model) => model.id === effectiveModelId)

  const activeProfile: HardwareProfile | undefined = useMemo(() => {
    if (profileKey === DETECTED_KEY) return detected ?? undefined
    return profiles?.find((profile) => profile.key === profileKey)
  }, [detected, profileKey, profiles])

  const backend = profileKey === CUSTOM_KEY ? custom.backend : activeProfile?.backend
  const {
    data: trainingCatalog,
    isSuccess: catalogLoaded,
    isError: catalogFailed,
  } = useTrainingQuantizations(backend)
  const { data: exportCatalog } = useExportQuantizations()

  // The effective choice is ALWAYS in the active device's catalog. If the user's
  // choice is not available on this device (e.g. switched from CUDA to the MPS
  // profile), it falls back to the device default and the reason is shown under the picker.
  const catalogKeys = (trainingCatalog ?? []).map((spec) => spec.key)
  const quantization = catalogKeys.includes(quantizationChoice)
    ? quantizationChoice
    : defaultTrainingQuantization(
        trainingCatalog ?? [],
        activeProfile?.usable_memory_mb,
        manualModel
          ? Math.round(shape.param_count_b * 1_000_000_000)
          : selectedCatalogModel?.param_count,
      )
  const choiceUnsupported = Boolean(
    quantizationChoice && trainingCatalog && !catalogKeys.includes(quantizationChoice),
  )

  const request: CapacityRequest = useMemo(() => {
    const base: CapacityRequest = {
      base_model_id: effectiveModelId || null,
      ...(manualModel
        ? {
            param_count: Math.round(shape.param_count_b * 1_000_000_000),
            hidden_size: shape.hidden_size,
            num_layers: shape.num_layers,
            num_attention_heads: shape.num_attention_heads,
            num_key_value_heads: shape.num_key_value_heads,
            vocab_size: shape.vocab_size,
            context_length: shape.context_length,
          }
        : {}),
      quantization,
      lora_r: loraR,
      per_device_batch_size: batchSize,
      max_seq_length: seqLength,
      gradient_checkpointing: true,
      inference_quantization: inferenceQuantization,
      inference_context_tokens: contextTokens,
    }
    if (profileKey === CUSTOM_KEY) {
      return { ...base, custom_hardware: { ...custom, memory_bandwidth_gbps: null } }
    }
    // The measured hardware is resolved on the server (`__detected__`): the client does
    // not send the measured values as "custom hardware"; profile notes and vendor
    // values (bandwidth, TDP) come from the server's measurement.
    return { ...base, hardware_profile: profileKey }
  }, [
    batchSize,
    contextTokens,
    custom,
    effectiveModelId,
    inferenceQuantization,
    loraR,
    manualModel,
    profileKey,
    quantization,
    seqLength,
    shape,
  ])

  const shapeValid =
    shape.param_count_b > 0 &&
    shape.hidden_size >= 64 &&
    shape.num_layers >= 1 &&
    shape.vocab_size >= 100
  const hasModel = manualModel ? shapeValid : Boolean(effectiveModelId)
  // No calculation is requested before the catalog arrives: otherwise an "egitilemez"
  // verdict with a quantization the device lacks would show, even for a moment.
  const quantizationReady = Boolean(quantization)
  // No calculation is requested before the measured hardware answers or while the switch
  // to it is pending: one used to go first for the fallback profile (8 GB CUDA) and be
  // replaced right away by a second one when the measurement arrived (UI walkthrough:
  // two requests on every open).
  const movingToStart =
    !movedToStart && profileKey === 'fallback-8gb' && (Boolean(detected) || Boolean(configuredKey))
  const startReady = detectionFetched && activeFetched && !movingToStart
  const { data: capacity, isLoading: capacityLoading } = useCapacity(
    request,
    hasModel && quantizationReady && startReady,
  )
  const { data: compatibility } = useCompatibilityMatrix(
    request,
    tab === 'compatibility' && quantizationReady && startReady,
  )
  // The hook is called BEFORE the early return and AFTER `compatibility` is defined.
  const { paged: pagedCompatibility, pagination: compatibilityPagination } = usePagedRows(
    compatibility?.rows ?? [],
    25,
  )

  if (profilesError && !profiles)
    return (
      <PageError error={profilesError} onRetry={() => void refetchProfiles()} className="m-6" />
    )
  if (profilesLoading || !profiles) return <LoadingPanel rows={8} className="m-6" />

  const profile = capacity?.hardware ?? activeProfile
  const training = capacity?.training
  const inference = capacity?.inference

  const matrixColumns: Column<QuantizationMatrixRow>[] = [
    {
      key: 'name',
      header: t('hardware.matrix.quantization'),
      cell: (row) => (
        <div>
          <p className="font-medium text-ink">{quantizationText('training', row, 'name')}</p>
          <p className="text-2xs text-ink-faint">
            {quantizationText('training', row, 'description')}
          </p>
        </div>
      ),
    },
    {
      key: 'bits',
      header: t('hardware.quantization.bits'),
      cell: (row) => row.bits,
      align: 'right',
    },
    {
      key: 'bytes',
      header: t('hardware.quantization.bytesPerParam'),
      cell: (row) => formatDecimal(row.bytes_per_param, 2),
      align: 'right',
    },
    {
      key: 'estimate',
      header: t('hardware.matrix.estimate'),
      cell: (row) => (row.supported_on_hardware ? formatVram(row.estimate_mb) : '—'),
      align: 'right',
    },
    {
      key: 'status',
      header: t('hardware.matrix.status'),
      cell: (row) =>
        row.supported_on_hardware ? (
          <ZoneBadge zone={row.zone} />
        ) : (
          <Badge tone="neutral">{t('hardware.quantization.unsupported')}</Badge>
        ),
    },
  ]

  const compatibilityColumns: Column<ModelCompatibilityRow>[] = [
    {
      key: 'model',
      header: t('hardware.compatibility.model'),
      cell: (row) => (
        <div className="min-w-0">
          <p className="truncate font-medium text-ink">{row.display_name}</p>
          <p className="truncate text-2xs text-ink-faint">{row.key}</p>
        </div>
      ),
    },
    {
      key: 'params',
      header: t('hardware.compatibility.params'),
      cell: (row) => formatParamCount(row.param_count),
      align: 'right',
    },
    {
      key: 'trainable',
      header: t('hardware.compatibility.trainable'),
      cell: (row) =>
        row.trainable ? (
          <ZoneBadge zone={row.training_zone} />
        ) : (
          <Badge tone="danger">{t('app.no')}</Badge>
        ),
    },
    {
      key: 'quant',
      header: t('hardware.compatibility.bestQuantization'),
      cell: (row) =>
        row.best_training_quantization ? <Code>{row.best_training_quantization}</Code> : '—',
    },
    {
      key: 'inferable',
      header: t('hardware.compatibility.inferable'),
      cell: (row) =>
        row.inferable ? (
          <ZoneBadge zone={row.inference_zone} />
        ) : (
          <Badge tone="danger">{t('app.no')}</Badge>
        ),
    },
    {
      key: 'context',
      header: t('hardware.compatibility.maxContext'),
      cell: (row) => (row.max_context_tokens ? formatNumber(row.max_context_tokens) : '—'),
      align: 'right',
    },
    {
      key: 'speed',
      header: t('hardware.compatibility.speed'),
      cell: (row) =>
        row.estimated_tokens_per_sec === null
          ? t('hardware.bandwidthUnknown')
          : formatRate(row.estimated_tokens_per_sec, t('hardware.inference.tokensPerSecUnit')),
      align: 'right',
    },
  ]

  return (
    <>
      <PageHeader
        title={t('hardware.title')}
        description={t('hardware.subtitle')}
        badge={
          metrics && (
            <Badge tone={metrics.trustworthy ? 'ok' : 'warn'}>
              {t(`hardware.measured.sources.${metrics.source}`)}
            </Badge>
          )
        }
      />
      <PageBody className="space-y-4">
        {metrics && !metrics.trustworthy && (
          <Alert tone="warn" title={t('hardware.measured.untrustworthy')}>
            {t('hardware.measured.containerWarning')}
          </Alert>
        )}

        <p className="max-w-3xl text-xs leading-relaxed text-ink-muted">{t('hardware.intro')}</p>

        <div className="grid gap-3 lg:grid-cols-[minmax(0,320px)_1fr]">
          {/* --- Left column: machine and model selection --- */}
          <div className="space-y-3">
            <Panel>
              <PanelHeader title={t('hardware.profile')} />
              <PanelBody className="space-y-3">
                <Field hint={t('hardware.profileHint')}>
                  <Select
                    value={profileKey}
                    onChange={(event) => setProfileKey(event.target.value)}
                  >
                    {detected && <option value={DETECTED_KEY}>★ {detected.name}</option>}
                    {profiles.map((item) => (
                      <option key={item.key} value={item.key}>
                        {hardwareProfileName(item)}
                        {item.is_fallback ? ` — ${t('hardware.fallback')}` : ''}
                      </option>
                    ))}
                    <option value={CUSTOM_KEY}>{t('hardware.customProfile')}</option>
                  </Select>
                </Field>

                {configuredKey && profileKey === configuredKey && (
                  <p className="text-2xs text-ink-muted">{t('hardware.configuredProfile')}</p>
                )}
                {profileKey === DETECTED_KEY && detected && (
                  <Button
                    size="sm"
                    variant="ghost"
                    onClick={() => {
                      // The measured machine is copied into "Kendi makinem": the values
                      // can be edited (e.g. to leave memory for other work).
                      setCustom({
                        name: detected.name,
                        backend: detected.backend as typeof custom.backend,
                        accelerator_memory_mb: detected.accelerator_memory_mb,
                        // An unmeasured field comes empty; the form's current value stays.
                        system_ram_mb: detected.system_ram_mb ?? custom.system_ram_mb,
                        cpu_cores: detected.cpu_cores ?? custom.cpu_cores,
                        unified_memory: detected.unified_memory,
                      })
                      setProfileKey(CUSTOM_KEY)
                    }}
                  >
                    {t('hardware.editDetected')}
                  </Button>
                )}
                {profileKey === CUSTOM_KEY && (
                  <div className="space-y-3 rounded-panel border border-line bg-surface-sunken p-3">
                    <Field label={t('hardware.backend')}>
                      <Select
                        value={custom.backend}
                        onChange={(event) =>
                          setCustom((previous) => ({
                            ...previous,
                            backend: event.target.value as typeof previous.backend,
                            unified_memory: event.target.value === 'mps',
                          }))
                        }
                      >
                        {(['cuda', 'mps', 'rocm', 'cpu'] as const).map((value) => (
                          <option key={value} value={value}>
                            {t(`hardware.backends.${value}`)}
                          </option>
                        ))}
                      </Select>
                    </Field>
                    <Field label={`${t('hardware.acceleratorMemory')} (MB)`}>
                      <Input
                        type="number"
                        min={1024}
                        step={1024}
                        value={custom.accelerator_memory_mb}
                        onChange={(event) =>
                          setCustom((previous) => ({
                            ...previous,
                            accelerator_memory_mb: Number(event.target.value),
                          }))
                        }
                      />
                    </Field>
                    <Field label={`${t('hardware.systemRam')} (MB)`}>
                      <Input
                        type="number"
                        min={1024}
                        step={1024}
                        value={custom.system_ram_mb}
                        onChange={(event) =>
                          setCustom((previous) => ({
                            ...previous,
                            system_ram_mb: Number(event.target.value),
                          }))
                        }
                      />
                    </Field>
                    <Field label={t('hardware.cpuCores')}>
                      <Input
                        type="number"
                        min={1}
                        value={custom.cpu_cores}
                        onChange={(event) =>
                          setCustom((previous) => ({
                            ...previous,
                            cpu_cores: Number(event.target.value),
                          }))
                        }
                      />
                    </Field>
                    <Checkbox
                      label={t('hardware.unifiedMemory')}
                      checked={custom.unified_memory}
                      onChange={(event) =>
                        setCustom((previous) => ({
                          ...previous,
                          unified_memory: event.target.checked,
                        }))
                      }
                    />
                  </div>
                )}

                {profile && (
                  <div className="space-y-2.5 border-t border-line pt-3">
                    <KeyValue
                      columns={2}
                      items={[
                        {
                          label: t('hardware.acceleratorMemory'),
                          value: formatVram(profile.accelerator_memory_mb),
                        },
                        {
                          label: t('hardware.usableMemory'),
                          value: formatVram(profile.usable_memory_mb),
                        },
                        {
                          label: t('hardware.cpuCores'),
                          value: profile.cpu_cores == null ? '—' : formatNumber(profile.cpu_cores),
                        },
                        {
                          label: t('hardware.bandwidth'),
                          value:
                            profile.memory_bandwidth_gbps === null
                              ? t('hardware.bandwidthUnknown')
                              : `${formatNumber(profile.memory_bandwidth_gbps)} GB/s`,
                        },
                      ]}
                    />
                    <div className="grid grid-cols-2 gap-1">
                      <CapabilityRow
                        label="bitsandbytes"
                        enabled={profile.capabilities.bitsandbytes}
                      />
                      <CapabilityRow
                        label="paged optim"
                        enabled={profile.capabilities.paged_optimizers}
                      />
                      <CapabilityRow
                        label="flash-attn"
                        enabled={profile.capabilities.flash_attention}
                      />
                      <CapabilityRow label="llama.cpp" enabled={profile.capabilities.llama_cpp} />
                      <CapabilityRow label="vLLM" enabled={profile.capabilities.vllm} />
                      <CapabilityRow label="MLX" enabled={profile.capabilities.mlx} />
                    </div>
                    {/* The backend's notes are merged with the profile notes on the server;
                        the text is built in the UI language from their codes. */}
                    {hardwareNotes(profile).map((note) => (
                      <p key={note} className="text-2xs leading-relaxed text-ink-faint">
                        {note}
                      </p>
                    ))}
                  </div>
                )}
              </PanelBody>
            </Panel>

            <Panel>
              <PanelHeader
                title={t('hardware.model.title')}
                actions={
                  isAdmin ? (
                    <div className="flex gap-1">
                      <Button size="sm" variant="ghost" onClick={() => setLocalOpen(true)}>
                        <HardDrive className="h-3.5 w-3.5" aria-hidden />
                        {t('localModels.button')}
                      </Button>
                      <Button size="sm" variant="ghost" onClick={() => setImportOpen(true)}>
                        <Download className="h-3.5 w-3.5" aria-hidden />
                        {t('hardware.import.addToCatalog')}
                      </Button>
                    </div>
                  ) : undefined
                }
              />
              <PanelBody className="space-y-3">
                <Field label={t('hardware.model.fromCatalog')}>
                  <Select
                    value={effectiveModelId}
                    onChange={(event) => setBaseModelId(event.target.value)}
                  >
                    {modelRows.map((model) => (
                      <option key={model.id} value={model.id}>
                        {model.display_name} · {formatParamCount(model.param_count)}
                      </option>
                    ))}
                    <option value={MANUAL_MODEL}>{t('hardware.model.manual')}</option>
                  </Select>
                </Field>
                {manualModel && (
                  <div
                    className="grid grid-cols-2 gap-3 rounded-panel border border-line bg-surface-sunken p-3"
                    data-testid="manual-model"
                  >
                    {(
                      [
                        ['param_count_b', `${t('hardware.model.paramCount')} (B)`, 0.1],
                        ['hidden_size', t('hardware.model.hiddenSize'), 64],
                        ['num_layers', t('hardware.model.numLayers'), 1],
                        ['num_attention_heads', t('hardware.model.attentionHeads'), 1],
                        ['num_key_value_heads', t('hardware.model.kvHeads'), 1],
                        ['vocab_size', t('hardware.model.vocabSize'), 100],
                        ['context_length', t('hardware.model.contextLength'), 128],
                      ] as const
                    ).map(([key, label, step]) => (
                      <Field
                        key={key}
                        label={label}
                        hint={
                          key === 'num_key_value_heads'
                            ? t('hardware.model.kvHeadsHint')
                            : undefined
                        }
                      >
                        <Input
                          type="number"
                          min={step}
                          step={step}
                          value={shape[key]}
                          onChange={(event) =>
                            setShape((previous) => ({
                              ...previous,
                              [key]: Number(event.target.value),
                            }))
                          }
                        />
                      </Field>
                    ))}
                  </div>
                )}
                <div className="grid grid-cols-2 gap-3">
                  <Field label="max_seq_length">
                    <Input
                      type="number"
                      min={128}
                      step={128}
                      value={seqLength}
                      onChange={(event) => setSeqLength(Number(event.target.value))}
                    />
                  </Field>
                  <Field label="batch_size">
                    <Input
                      type="number"
                      min={1}
                      value={batchSize}
                      onChange={(event) => setBatchSize(Number(event.target.value))}
                    />
                  </Field>
                  <Field label="lora_r">
                    <Input
                      type="number"
                      min={4}
                      step={4}
                      value={loraR}
                      onChange={(event) => setLoraR(Number(event.target.value))}
                    />
                  </Field>
                  <Field label={t('hardware.inference.contextTokens')}>
                    <Input
                      type="number"
                      min={256}
                      step={256}
                      value={contextTokens}
                      onChange={(event) => setContextTokens(Number(event.target.value))}
                    />
                  </Field>
                </div>
                <Field
                  label={t('hardware.quantization.trainingCatalog')}
                  hint={
                    choiceUnsupported
                      ? t('hardware.quantization.switchedForDevice', {
                          choice: quantizationChoice,
                          fallback: quantization,
                        })
                      : undefined
                  }
                >
                  <Select
                    value={quantization}
                    onChange={(event) => setQuantizationChoice(event.target.value)}
                  >
                    {(trainingCatalog ?? []).map((spec) => (
                      <option key={spec.key} value={spec.key}>
                        {quantizationText('training', spec, 'name')}
                      </option>
                    ))}
                  </Select>
                </Field>
                <Field label={t('hardware.quantization.exportCatalog')}>
                  <Select
                    value={inferenceQuantization}
                    onChange={(event) => setInferenceQuantization(event.target.value)}
                  >
                    {(exportCatalog ?? []).map((spec) => (
                      <option key={spec.key} value={spec.key}>
                        {quantizationText('export', spec, 'name')}
                      </option>
                    ))}
                  </Select>
                </Field>
              </PanelBody>
            </Panel>
          </div>

          {/* --- Right column: results --- */}
          <div className="space-y-3">
            <Tabs
              active={tab}
              onChange={setTab}
              tabs={[
                { key: 'capacity', label: t('hardware.calculate') },
                { key: 'compatibility', label: t('hardware.compatibility.title') },
                { key: 'catalog', label: t('hardware.quantization.title') },
                { key: 'measured', label: t('hardware.measured.title') },
                { key: 'make-or-buy', label: t('hardware.makeOrBuy.title') },
              ]}
            />

            {tab === 'capacity' &&
              (!hasModel ? (
                // If the manually entered shape is invalid (e.g. vocabulary size 0), it used to say
                // "Model katalogu bos"; the catalog is not empty, the shape is incomplete.
                manualModel ? (
                  <EmptyState
                    icon={Cpu}
                    title={t('hardware.model.shapeInvalid')}
                    description={t('hardware.model.shapeInvalidHint')}
                  />
                ) : (
                  <EmptyState
                    icon={Cpu}
                    title={t('hardware.compatibility.empty')}
                    description={t('hardware.model.title')}
                  />
                )
              ) : !quantizationReady && (catalogLoaded || catalogFailed) ? (
                <Alert tone="warn">{t('hardware.quantization.catalogUnavailable')}</Alert>
              ) : capacityLoading || !training || !inference ? (
                <LoadingPanel rows={6} />
              ) : (
                <div className="space-y-3">
                  <div className="grid gap-3 sm:grid-cols-2">
                    <Panel>
                      <PanelHeader
                        title={t('hardware.training.title')}
                        actions={<CapacityBadges {...training} />}
                      />
                      <PanelBody className="space-y-3">
                        <Stat
                          label={t('hardware.training.estimate')}
                          value={formatVram(training.estimate_mb)}
                          hint={
                            <Progress
                              value={training.estimate_mb}
                              max={training.usable_memory_mb}
                              tone={
                                ZONE_TONE[capacityVerdict(training).zone] === 'ok'
                                  ? 'signal'
                                  : ZONE_TONE[capacityVerdict(training).zone]
                              }
                            />
                          }
                        />
                        <KeyValue
                          columns={2}
                          items={[
                            {
                              label: t('hardware.training.utilization'),
                              value: formatPercent(training.utilization),
                            },
                            {
                              label: t('hardware.usableMemory'),
                              value: formatVram(training.usable_memory_mb),
                            },
                            {
                              label: t('hardware.training.method'),
                              value: t(`hardware.training.methods.${training.method}`, {
                                defaultValue: training.method,
                              }),
                            },
                            {
                              label: t('hardware.training.title'),
                              // If the block comes from an incompatibility, not memory,
                              // it says "bu cihazda desteklenmiyor" instead of "egitilemez";
                              // the occupancy is shown separately above.
                              value: training.feasible
                                ? t('hardware.training.feasible')
                                : capacityVerdict(training).unsupported
                                  ? t('hardware.training.unsupportedOnDevice')
                                  : t('hardware.training.notFeasible'),
                            },
                          ]}
                        />
                        <div>
                          <p className="label-caps mb-1.5">{t('hardware.training.breakdown')}</p>
                          <div className="space-y-1">
                            {Object.entries(training.breakdown).map(([key, value]) => (
                              <div key={key} className="flex justify-between text-xs">
                                <span className="text-ink-muted">
                                  {t(`hardware.training.parts.${key}`, { defaultValue: key })}
                                </span>
                                <span className="font-mono text-ink">{formatVram(value)}</span>
                              </div>
                            ))}
                          </div>
                        </div>
                        <BlockerList blockers={training.blockers} />
                      </PanelBody>
                    </Panel>

                    <Panel>
                      <PanelHeader
                        title={t('hardware.inference.title')}
                        actions={<CapacityBadges {...inference} />}
                      />
                      <PanelBody className="space-y-3">
                        <Stat
                          label={t('hardware.inference.total')}
                          value={formatVram(inference.total_mb)}
                          hint={
                            <Progress
                              value={inference.total_mb}
                              max={inference.usable_memory_mb}
                              tone={
                                ZONE_TONE[capacityVerdict(inference).zone] === 'ok'
                                  ? 'signal'
                                  : ZONE_TONE[capacityVerdict(inference).zone]
                              }
                            />
                          }
                        />
                        <KeyValue
                          columns={2}
                          items={[
                            {
                              label: t('hardware.inference.weights'),
                              value: formatVram(inference.weights_mb),
                            },
                            {
                              label: t('hardware.inference.kvCache'),
                              value: formatVram(inference.kv_cache_mb),
                            },
                            {
                              label: t('hardware.inference.maxContext'),
                              value: inference.max_context_tokens
                                ? formatNumber(inference.max_context_tokens)
                                : '—',
                            },
                            {
                              label: t('hardware.inference.tokensPerSec'),
                              value:
                                inference.estimated_tokens_per_sec === null
                                  ? t('hardware.bandwidthUnknown')
                                  : formatRate(
                                      inference.estimated_tokens_per_sec,
                                      t('hardware.inference.tokensPerSecUnit'),
                                    ),
                            },
                          ]}
                        />
                        <p className="text-2xs leading-relaxed text-ink-faint">
                          {inference.estimated_tokens_per_sec === null
                            ? t('hardware.bandwidthUnknownHint')
                            : t('hardware.inference.speedHint')}
                        </p>
                        <BlockerList blockers={inference.blockers} />
                      </PanelBody>
                    </Panel>
                  </div>

                  <Panel>
                    <PanelHeader
                      title={t('hardware.training.recommended')}
                      description={t('hardware.training.recommendedHint')}
                    />
                    <PanelBody>
                      {capacity?.recommended_config ? (
                        <>
                          <KeyValue
                            columns={3}
                            items={[
                              {
                                label: t('hardware.quantization.title'),
                                value: <Code>{capacity.recommended_config.quantization}</Code>,
                              },
                              {
                                label: 'max_seq_length',
                                value: formatNumber(capacity.recommended_config.max_seq_length),
                              },
                              {
                                label: 'batch × accum',
                                value: `${capacity.recommended_config.per_device_batch_size} × ${capacity.recommended_config.gradient_accumulation_steps}`,
                              },
                              {
                                label: 'lora_r / alpha',
                                value: `${capacity.recommended_config.lora_r} / ${capacity.recommended_config.lora_alpha}`,
                              },
                              {
                                label: 'optim',
                                value: <Code>{capacity.recommended_config.optim}</Code>,
                              },
                              {
                                label: t('hardware.training.estimate'),
                                value: formatVram(capacity.recommended_config.estimated_vram_mb),
                              },
                            ]}
                          />
                          {capacity.recommended_config.tight && (
                            <Alert tone="warn" className="mt-3">
                              {t('hardware.training.tight')}
                            </Alert>
                          )}
                          {selectedCatalogModel?.task_types.includes('llm-sft') && (
                            <Button
                              size="sm"
                              variant="secondary"
                              className="mt-3"
                              onClick={() =>
                                navigate(
                                  newTrainingLink(
                                    selectedCatalogModel.id,
                                    capacity.recommended_config!,
                                  ),
                                )
                              }
                            >
                              {t('hardware.training.useInNewRun')}
                            </Button>
                          )}
                        </>
                      ) : (
                        <p className="text-xs text-ink-muted">
                          {t('hardware.training.recommendedNone')}
                        </p>
                      )}
                    </PanelBody>
                  </Panel>

                  <Panel>
                    <PanelHeader title={t('hardware.matrix.title')} />
                    <DataTable
                      columns={matrixColumns}
                      rows={capacity?.quantization_matrix ?? []}
                      rowKey={(row) => row.key}
                      dense
                    />
                  </Panel>
                </div>
              ))}

            {tab === 'compatibility' &&
              (!compatibility ? (
                <LoadingPanel rows={8} />
              ) : (
                <Panel>
                  <PanelHeader
                    title={t('hardware.compatibility.title')}
                    description={t('hardware.compatibility.summary', {
                      trainable: compatibility.trainable_count,
                      inferable: compatibility.inferable_count,
                      total: compatibility.rows.length,
                    })}
                  />
                  <DataTable
                    columns={compatibilityColumns}
                    rows={pagedCompatibility}
                    rowKey={(row) => row.key}
                    dense
                    empty={<EmptyState icon={Gauge} title={t('hardware.compatibility.empty')} />}
                  />
                  <Pagination {...compatibilityPagination} />
                </Panel>
              ))}

            {tab === 'catalog' && (
              <div className="space-y-3">
                <Alert tone="info" title={t('hardware.quantization.title')}>
                  {t('hardware.quantization.catalogHint')}
                </Alert>
                <Panel>
                  <PanelHeader title={t('hardware.quantization.trainingCatalog')} />
                  <DataTable<TrainingQuantizationSpec>
                    dense
                    rows={trainingCatalog ?? []}
                    rowKey={(row) => row.key}
                    columns={[
                      {
                        key: 'name',
                        header: t('hardware.matrix.quantization'),
                        cell: (row) => (
                          <div>
                            <p className="font-medium text-ink">
                              {quantizationText('training', row, 'name')}
                            </p>
                            <p className="text-2xs text-ink-faint">
                              {quantizationText('training', row, 'description')}
                            </p>
                          </div>
                        ),
                      },
                      {
                        key: 'family',
                        header: t('hardware.quantization.family'),
                        cell: (row) => <Code>{row.family}</Code>,
                      },
                      {
                        key: 'bytes',
                        header: t('hardware.quantization.bytesPerParam'),
                        cell: (row) => formatDecimal(row.bytes_per_param, 2),
                        align: 'right',
                      },
                      {
                        key: 'quality',
                        header: t('hardware.quantization.qualityLoss'),
                        cell: (row) => quantizationLevel('loss', row.quality_loss),
                      },
                      {
                        key: 'prequant',
                        header: t('hardware.quantization.requiresPrequantized'),
                        cell: (row) =>
                          row.requires_prequantized ? (
                            <Badge tone="warn">{t('app.yes')}</Badge>
                          ) : (
                            <span className="text-ink-faint">{t('app.no')}</span>
                          ),
                      },
                    ]}
                  />
                </Panel>
                <Panel>
                  <PanelHeader title={t('hardware.quantization.exportCatalog')} />
                  <DataTable<ExportQuantizationSpec>
                    dense
                    rows={exportCatalog ?? []}
                    rowKey={(row) => row.key}
                    columns={[
                      {
                        key: 'name',
                        header: t('hardware.matrix.quantization'),
                        cell: (row) => (
                          <div>
                            <p className="font-medium text-ink">
                              {quantizationText('export', row, 'name')}
                            </p>
                            <p className="text-2xs text-ink-faint">
                              {quantizationText('export', row, 'description')}
                            </p>
                          </div>
                        ),
                      },
                      {
                        key: 'family',
                        header: t('hardware.quantization.family'),
                        cell: (row) => <Code>{row.family}</Code>,
                      },
                      {
                        key: 'bytes',
                        header: t('hardware.quantization.bytesPerParam'),
                        cell: (row) => formatDecimal(row.bytes_per_param, 2),
                        align: 'right',
                      },
                      {
                        key: 'quality',
                        // An export row carries a quality level (`quality`), not a loss; the
                        // nonexistent `quality_loss` used to be read and the column stayed empty.
                        header: t('hardware.quantization.quality'),
                        cell: (row) => quantizationLevel('quality', row.quality),
                      },
                      {
                        key: 'targets',
                        header: t('hardware.quantization.targets'),
                        cell: (row) => (
                          <div className="flex flex-wrap gap-1">
                            {(row.targets ?? []).map((target) => (
                              <Badge key={target} tone="outline">
                                {target}
                              </Badge>
                            ))}
                          </div>
                        ),
                      },
                    ]}
                  />
                </Panel>
              </div>
            )}

            {tab === 'measured' &&
              (!metrics ? (
                <LoadingPanel rows={6} />
              ) : (
                <Panel>
                  <PanelHeader
                    title={t('hardware.measured.title')}
                    // Instead of the server's ASCII text (and its "Docker VM'i" note, wrong on
                    // Linux), the source's own explanation in the UI language.
                    description={t(`hardware.measured.sourceDescriptions.${metrics.source}`, {
                      defaultValue: '',
                    })}
                    actions={
                      <Badge tone={metrics.trustworthy ? 'ok' : 'warn'}>
                        {metrics.trustworthy
                          ? t('hardware.measured.trustworthy')
                          : t('hardware.measured.untrustworthy')}
                      </Badge>
                    }
                  />
                  <PanelBody className="space-y-4">
                    {/* The unreliable measurement warning is shown once at the top of the page
                        (translated); the server's ASCII warning text is not repeated here. */}
                    <KeyValue
                      columns={3}
                      items={[
                        { label: t('hardware.measured.source'), value: metrics.source },
                        { label: 'hostname', value: metrics.hostname ?? '—' },
                        { label: 'platform', value: metrics.platform ?? '—' },
                        {
                          label: t('hardware.measured.cpuModel'),
                          value: metrics.cpu.model ?? '—',
                        },
                        {
                          label: t('hardware.cpuCores'),
                          value: t('hardware.measured.coresValue', {
                            logical: metrics.cpu.logical_cores ?? '—',
                            physical: metrics.cpu.physical_cores ?? '—',
                          }),
                        },
                        {
                          label: t('hardware.systemRam'),
                          value: formatVram(metrics.memory.total_mb),
                        },
                        {
                          label: t('hardware.measured.swap'),
                          value: formatVram(metrics.memory.swap_used_mb),
                        },
                        {
                          label: t('hardware.bandwidth'),
                          value:
                            metrics.memory.bandwidth_gbps == null
                              ? t('hardware.bandwidthUnknown')
                              : t('hardware.measured.bandwidthValue', {
                                  value: formatNumber(metrics.memory.bandwidth_gbps),
                                }),
                        },
                        {
                          label: t('hardware.measured.agentVersion'),
                          value: metrics.agent_version ?? '—',
                        },
                      ]}
                    />

                    {(metrics.gpus ?? []).length > 0 && (
                      <div>
                        <p className="label-caps mb-1.5 flex items-center gap-1.5">
                          <ShieldCheck className="h-3.5 w-3.5" aria-hidden />
                          {t('hardware.measured.gpus')}
                        </p>
                        <div className="space-y-2">
                          {(metrics.gpus ?? []).map((gpu, index) => (
                            <MeasuredGpu key={`${gpu.name ?? 'gpu'}-${index}`} gpu={gpu} />
                          ))}
                        </div>
                      </div>
                    )}

                    {(metrics.disks ?? []).length > 0 && (
                      <div>
                        <p className="label-caps mb-1.5 flex items-center gap-1.5">
                          <HardDrive className="h-3.5 w-3.5" aria-hidden />
                          {t('hardware.measured.disks')}
                        </p>
                        <div className="space-y-1.5">
                          {(metrics.disks ?? []).map((disk) => (
                            <div key={disk.path} className="text-xs">
                              <div className="flex justify-between">
                                <Code>{disk.path}</Code>
                                <span className="text-ink-muted">
                                  {formatBytes(disk.used_bytes)} / {formatBytes(disk.total_bytes)}
                                </span>
                              </div>
                              <Progress value={disk.used_bytes} max={disk.total_bytes} />
                            </div>
                          ))}
                        </div>
                      </div>
                    )}
                  </PanelBody>
                </Panel>
              ))}

            {tab === 'make-or-buy' && (
              <MakeOrBuyPanel
                profileKey={profileKey}
                baseModelId={effectiveModelId}
                modelName={selectedCatalogModel?.display_name ?? null}
              />
            )}
          </div>
        </div>
      </PageBody>
      <ImportHubModelDialog open={importOpen} onClose={() => setImportOpen(false)} />
      <LocalModelsDialog open={localOpen} onClose={() => setLocalOpen(false)} />
    </>
  )
}

/**
 * G — Build/buy.
 *
 * The electricity of a single run is measured in cents and does not drive a
 * decision. What decides is the upfront hardware cost divided by the monthly
 * volume: on your own machine most of the cost is sunk; in the cloud it is marginal.
 *
 * Throughput is not taken from the user — it is measured from the platform's own runs.
 * Prices vary by machine, country and date, so they are taken from the user
 * and no default is made up.
 */
/** Empty input = not entered; a non-number also counts as not entered. */
function parseOptional(value: string): number | null {
  if (value.trim() === '') return null
  const parsed = Number(value)
  return Number.isFinite(parsed) ? parsed : null
}

function MakeOrBuyPanel({
  profileKey,
  baseModelId,
  modelName,
}: {
  profileKey: string
  baseModelId: string
  modelName: string | null
}) {
  const { t, i18n } = useTranslation()
  const calculate = useMakeOrBuy()
  /** The server's ASCII Turkish text; shown in the UI language if there is a translation. */
  const translated = (key: string, fallback: string) =>
    i18n.exists(key) ? String(t(key as never)) : fallback
  const [tokensPerMonth, setTokensPerMonth] = useState(10_000_000)
  // Price and electricity vary by machine, country and date: no default is
  // made up (300 USD and 0.15 USD/kWh used to be prefilled).
  const [hardwarePrice, setHardwarePrice] = useState('')
  const [months, setMonths] = useState(36)
  const [electricity, setElectricity] = useState('')
  const [powerWatts, setPowerWatts] = useState('')
  const [cloudSpeed, setCloudSpeed] = useState(1)
  const result = calculate.data
  const price = parseOptional(hardwarePrice)
  const kwhPrice = parseOptional(electricity)
  const power = parseOptional(powerWatts)
  // A manually entered machine has no catalog or vendor TDP: power is entered by hand and
  // the profile key is not sent (the server does not know `__custom__`).
  const customMachine = profileKey === CUSTOM_KEY
  const ready =
    price !== null &&
    price >= 0 &&
    kwhPrice !== null &&
    kwhPrice >= 0 &&
    (!customMachine || (power !== null && power > 0))

  function submit() {
    if (!ready) return
    calculate.mutate({
      tokens_per_month: tokensPerMonth,
      hardware_price: price,
      amortization_months: months,
      electricity_price_per_kwh: kwhPrice,
      ...(customMachine ? {} : { hardware_profile: profileKey }),
      cloud_relative_speed: cloudSpeed,
      // The measured speed depends on the model and the card; if empty, all models are counted.
      ...(baseModelId ? { base_model_id: baseModelId } : {}),
      ...(power !== null && power > 0 ? { power_watts: power } : {}),
    })
  }

  const error = calculate.error as { code?: string; message?: string } | null

  return (
    <div className="space-y-4">
      <Panel>
        <PanelHeader
          title={t('hardware.makeOrBuy.subtitle')}
          description={t('hardware.makeOrBuy.intro')}
        />
        <PanelBody className="space-y-4">
          <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-5">
            {/* NumberField does not take the Field's ID: the label is attached with
                `aria-label` (these three fields used to be unnamed for screen readers). */}
            <Field label={t('hardware.makeOrBuy.tokensPerMonth')}>
              <NumberField
                value={tokensPerMonth}
                onValueChange={setTokensPerMonth}
                min={1}
                step={1_000_000}
                aria-label={t('hardware.makeOrBuy.tokensPerMonth')}
              />
            </Field>
            <Field label={t('hardware.makeOrBuy.hardwarePrice')} required>
              <Input
                type="number"
                inputMode="decimal"
                min={0}
                step={50}
                value={hardwarePrice}
                onChange={(event) => setHardwarePrice(event.target.value)}
              />
            </Field>
            <Field label={t('hardware.makeOrBuy.amortization')}>
              <NumberField
                value={months}
                onValueChange={setMonths}
                min={1}
                max={120}
                step={6}
                aria-label={t('hardware.makeOrBuy.amortization')}
              />
            </Field>
            <Field label={t('hardware.makeOrBuy.electricity', { currency: 'USD' })} required>
              <Input
                type="number"
                inputMode="decimal"
                min={0}
                step={0.01}
                value={electricity}
                onChange={(event) => setElectricity(event.target.value)}
              />
            </Field>
            <Field
              label={t('hardware.makeOrBuy.powerWatts')}
              hint={
                customMachine
                  ? t('hardware.makeOrBuy.powerRequiredCustom')
                  : t('hardware.makeOrBuy.powerFromProfile')
              }
            >
              <Input
                type="number"
                inputMode="decimal"
                min={1}
                step={5}
                value={powerWatts}
                onChange={(event) => setPowerWatts(event.target.value)}
              />
            </Field>
            <Field
              label={t('hardware.makeOrBuy.cloudSpeed')}
              hint={t('hardware.makeOrBuy.cloudSpeedHint')}
            >
              <NumberField
                value={cloudSpeed}
                onValueChange={setCloudSpeed}
                min={1}
                max={50}
                aria-label={t('hardware.makeOrBuy.cloudSpeed')}
              />
            </Field>
          </div>
          <p className="text-2xs text-ink-faint">
            {modelName
              ? t('hardware.makeOrBuy.throughputScope', { model: modelName })
              : t('hardware.makeOrBuy.throughputScopeAll')}
          </p>
          <Button size="sm" onClick={submit} loading={calculate.isPending} disabled={!ready}>
            <Gauge className="h-3.5 w-3.5" />
            {t('hardware.makeOrBuy.calculate')}
          </Button>
          {!ready && (
            <p className="text-2xs text-ink-faint">{t('hardware.makeOrBuy.pricesRequired')}</p>
          )}

          {error &&
            (error.code === 'throughput_not_measured' ? (
              <Alert tone="warn">{t('hardware.makeOrBuy.throughputMissing')}</Alert>
            ) : error.code === 'power_not_known' ? (
              <Alert tone="warn">{t('hardware.makeOrBuy.powerMissing')}</Alert>
            ) : (
              <Alert tone="danger">{error.message}</Alert>
            ))}
        </PanelBody>
      </Panel>

      {result && (
        <>
          <Alert tone="info">
            {t('hardware.makeOrBuy.throughputSource', {
              count: result.throughput_source.run_count,
              tokens: formatNumber(Math.round(result.measured.tokens_per_second)),
              power:
                result.throughput_source.power_source === 'user'
                  ? t('hardware.makeOrBuy.powerUser', {
                      watts: formatNumber(result.measured.power_watts),
                    })
                  : t('hardware.makeOrBuy.powerProfile', {
                      watts: formatNumber(result.measured.power_watts),
                      profile: result.throughput_source.power_profile ?? '—',
                    }),
            })}
          </Alert>
          {/* The calculation's known bias. The result should not be trusted without seeing it. */}
          {!result.assumptions.cloud_speed_is_measured && (
            <Alert tone="warn">
              {result.assumptions.cloud_relative_speed > 1
                ? t('hardware.makeOrBuy.biasUserRatio', {
                    ratio: formatDecimal(result.assumptions.cloud_relative_speed, 1),
                  })
                : t('hardware.makeOrBuy.biasSameSpeed')}
            </Alert>
          )}
          {result.demand.exceeds_capacity && (
            <Alert tone="danger">{t('hardware.makeOrBuy.exceedsCapacity')}</Alert>
          )}

          <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
            <Stat
              label={t('hardware.makeOrBuy.ownTotal')}
              value={`${formatDecimal(result.own.total_per_month, 2)} ${result.currency}`}
              tone="signal"
            />
            <Stat
              label={t('hardware.makeOrBuy.amortizationRow')}
              value={`${formatDecimal(result.own.monthly_amortization, 2)} ${result.currency}`}
            />
            <Stat
              label={t('hardware.makeOrBuy.electricityRow')}
              value={`${formatDecimal(result.own.electricity_per_month, 2)} ${result.currency}`}
            />
            <Stat
              label={t('hardware.makeOrBuy.hoursNeeded')}
              value={
                result.demand.hours_per_month == null
                  ? '—'
                  : formatDecimal(result.demand.hours_per_month, 1)
              }
            />
          </div>

          <Panel>
            <PanelHeader
              title={t('hardware.makeOrBuy.title')}
              description={t('hardware.makeOrBuy.priceDisclaimer')}
            />
            <DataTable<MakeOrBuyComparison>
              columns={[
                {
                  key: 'name',
                  header: t('hardware.makeOrBuy.option'),
                  cell: (row) => (
                    <div className="space-y-0.5">
                      <div className="text-xs font-medium text-ink">
                        {translated(`hardware.makeOrBuy.cloudOptions.${row.key}.name`, row.name)}
                      </div>
                      <div className="text-2xs text-ink-faint">
                        {translated(`hardware.makeOrBuy.cloudOptions.${row.key}.note`, row.note)}
                      </div>
                      <div className="text-2xs text-ink-faint">
                        {t('hardware.makeOrBuy.priceAsOf', { date: row.as_of })}
                      </div>
                    </div>
                  ),
                },
                {
                  key: 'monthly',
                  header: t('hardware.makeOrBuy.perMonth', { currency: result.currency }),
                  align: 'right',
                  cell: (row) => formatDecimal(row.cloud_cost_per_month, 2),
                },
                {
                  key: 'verdict',
                  header: '',
                  cell: (row) => (
                    <Badge tone={row.own_is_cheaper ? 'ok' : 'warn'}>
                      {row.own_is_cheaper
                        ? t('hardware.makeOrBuy.ownCheaper')
                        : t('hardware.makeOrBuy.cloudCheaper')}
                    </Badge>
                  ),
                },
                {
                  key: 'breakeven',
                  header: t('hardware.makeOrBuy.breakeven'),
                  align: 'right',
                  cell: (row) =>
                    row.breakeven_tokens_per_month == null ? (
                      <span className="text-2xs text-ink-faint">
                        {t('hardware.makeOrBuy.breakevenNever')}
                      </span>
                    ) : (
                      <span
                        className={
                          row.breakeven_reachable === false ? 'text-2xs text-warn' : 'text-2xs'
                        }
                      >
                        {t('hardware.makeOrBuy.breakevenTokens', {
                          tokens: formatNumber(row.breakeven_tokens_per_month),
                        })}
                        {row.breakeven_reachable === false &&
                          ` — ${t('hardware.makeOrBuy.breakevenUnreachable')}`}
                      </span>
                    ),
                },
              ]}
              rows={result.cloud}
              rowKey={(row) => row.key}
            />
          </Panel>
        </>
      )}
    </div>
  )
}
