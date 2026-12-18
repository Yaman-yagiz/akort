import type { TFunction } from 'i18next'
import {
  ArrowLeft,
  Boxes,
  Download,
  FlaskConical,
  GitCompareArrows,
  PackageOpen,
  PackagePlus,
  PlayCircle,
  Radio,
  ShieldCheck,
  Square,
  Timer,
  Trash2,
  Zap,
} from 'lucide-react'
import { useEffect, useMemo, useState } from 'react'
import { useTranslation } from 'react-i18next'
import { RunSummaryStrip } from '@/components/domain/RunSummaryStrip'
import { RunEvidenceTab } from '@/components/domain/RunEvidenceTab'
import { Link, useNavigate, useParams, useSearchParams } from 'react-router-dom'
import { type ChartSeries } from '@/components/charts/MetricChart'
import { VramTimeSeries } from '@/components/charts/SimpleCharts'
import { ConfirmDeleteDialog } from '@/components/domain/ConfirmDialog'
import { CreateVersionDialog } from '@/components/domain/CreateVersionDialog'
import { FailureDetails } from '@/components/domain/FailureDetails'
import {
  canResume,
  earlyStoppingPatience,
  orderCheckpoints,
  savedModelStep,
  stoppedEarly,
} from '@/components/domain/lifecycle'
import { LogViewer } from '@/components/domain/LogViewer'
import { NextStepsStrip } from '@/components/domain/NextStepsStrip'
import { InstructionGuardAlert } from '@/components/domain/InstructionGuardAlert'
import { RunWarningAlerts } from '@/components/domain/RunWarningAlerts'
import { OverfitAlert } from '@/components/domain/OverfitAlert'
import { RunFailureCard } from '@/components/domain/RunFailureCard'
import { RunMetricPanels } from '@/components/domain/RunMetricPanels'
import { RunStageRail } from '@/components/domain/RunStageRail'
import { StartEvaluationDialog } from '@/components/domain/StartEvaluationDialog'
import { JobStatusBadge, MockBadge } from '@/components/domain/StatusBadge'
import { VramGauge } from '@/components/domain/VramGauge'
import { PageError } from '@/components/domain/PageError'
import { PageBody, PageHeader } from '@/components/layout/AppShell'
import {
  Alert,
  Badge,
  Button,
  Code,
  EmptyState,
  LoadingPanel,
  Panel,
  PanelBody,
  PanelHeader,
  Progress,
  Stat,
  Tabs,
  toast,
} from '@/components/ui'
import { Column, DataTable, KeyValue } from '@/components/ui/table'
import {
  awaitingPostProcessing,
  livePollInterval,
  mergeLogs,
  usePostProcessingWait,
  useRunStream,
  useRunStreamInvalidation,
} from '@/hooks/useRunStream'
import {
  useCancelJob,
  useDeleteJob,
  useDeleteCheckpoint,
  useGpuDevices,
  useJob,
  useRunWarnings,
  useProtectCheckpoint,
  useResumeJob,
  useRunCheckpoints,
  useRunErrorLogs,
  useRunLogs,
  useRunMetrics,
  useRunReport,
  useRunSamples,
  useRunVersions,
  useTemplates,
} from '@/hooks/queries'
import { ApiError, api } from '@/lib/api'
import {
  formatBytes,
  formatDateTime,
  formatDecimal,
  formatDuration,
  formatNumber,
  formatPercent,
  formatVram,
} from '@/lib/format'
import { metricLabel } from '@/lib/metrics'
import { useContextCommands } from '@/lib/paletteContext'
import { useAuthStore } from '@/store/auth'
import { useUiStore } from '@/store/ui'
import type { Checkpoint, GpuDevice, JobDetail, ResourceUsage } from '@/lib/types'

const ACTIVE_STATUSES = new Set(['queued', 'preparing', 'running'])

/** Tabs that can be opened with `?tab=` (e.g. "Kosu raporunu ac" from the compliance file). */
const RUN_TABS = new Set(['live', 'evidence', 'report', 'logs', 'checkpoints', 'samples', 'config'])

/** Target for the evaluation dialog: a version or a checkpoint. */
interface EvaluateTarget {
  versionId?: string
  checkpointId?: string
  label: string
}

/** Why the server refused to delete a checkpoint (shown persistently above the row). */
interface DeleteRefusal {
  step: number
  message: string
  /** Info for retrying with explicit confirmation after a best-checkpoint rejection. */
  retryBest?: { checkpoint: Checkpoint; confirmName: string; reason: string }
}

// On unified memory "VRAM" is not a separate counter; the label becomes "Tepe bellek".
const UNIFIED_PEAK_KINDS = new Set(['process_rss', 'process_unified', 'unified_device_delta'])

export default function RunDetailPage() {
  const { t } = useTranslation()
  const { jobId } = useParams<{ jobId: string }>()
  const navigate = useNavigate()
  const [searchParams] = useSearchParams()
  // The card row only on machines with more than one GPU (services/gpu_devices).
  const { data: gpuDevices } = useGpuDevices()
  const autoScroll = useUiStore((state) => state.logAutoScroll)
  const setAutoScroll = useUiStore((state) => state.setLogAutoScroll)
  const [tab, setTab] = useState(() => {
    const requested = searchParams.get('tab')
    return requested && RUN_TABS.has(requested) ? requested : 'live'
  })
  const [checkpointToDelete, setCheckpointToDelete] = useState<Checkpoint | null>(null)
  const [deleteRefusal, setDeleteRefusal] = useState<DeleteRefusal | null>(null)
  const [cancelOpen, setCancelOpen] = useState(false)
  const [deleteOpen, setDeleteOpen] = useState(false)
  const [evaluateTarget, setEvaluateTarget] = useState<EvaluateTarget | null>(null)
  const [versionDialog, setVersionDialog] = useState<{ checkpointId?: string } | null>(null)
  // While the SSE connection is open, the job and checkpoints are NOT polled: status, stage
  // and checkpoint events come from the stream and refresh the related query. If the
  // connection drops, polling turns back on.
  const [streamConnected, setStreamConnected] = useState(false)

  const {
    data: job,
    isLoading,
    error,
    refetch,
  } = useJob(jobId, {
    // After the verdict it is also watched until post-processing ends (`post_processed_at`).
    refetchInterval: (query) =>
      livePollInterval(
        ACTIVE_STATUSES.has(query.state.data?.status ?? '') ||
          awaitingPostProcessing(query.state.data),
        streamConnected,
        5000,
      ),
  })
  // Buttons follow the permissions in the run's project (RBAC); the server decides.
  // Deleting checkpoints and runs needs `training:delete` (maintainer, owner, admin).
  const jobProjectId = job?.project_id
  const canTrain = useAuthStore((state) => state.can('training:run', jobProjectId))
  const canDelete = useAuthStore((state) => state.can('training:delete', jobProjectId))
  const canAddVersion = useAuthStore((state) => state.can('model:write', jobProjectId))
  const canEvaluateRun = useAuthStore((state) => state.can('evaluation:run', jobProjectId))
  const canExport = useAuthStore((state) => state.can('export:run', jobProjectId))
  const runId = job?.run?.id
  const isActive = ACTIVE_STATUSES.has(job?.status ?? '')
  const isCompleted = job?.status === 'completed'
  const failed = job?.status === 'failed' || job?.status === 'orphaned'
  const postProcessingFailed = isCompleted && job?.error_code === 'post_processing'
  // The verdict arrives BEFORE post-processing: the model version is written a few seconds later.
  // The stream stays open until then; otherwise the page says "no version" and the user
  // could create a second version (live, Arch 2026-10-25).
  const postProcessing = usePostProcessingWait(job)

  const invalidateOnEvent = useRunStreamInvalidation(jobId, runId)
  const stream = useRunStream(runId, isActive || postProcessing, { onEvent: invalidateOnEvent })
  // What peak memory measures (services/resources.peak_memory_label).
  const peakKind = job?.run?.resource_usage?.peak_memory?.kind ?? null
  const peakLabel = job?.run?.resource_usage?.peak_memory?.label ?? null
  useEffect(() => setStreamConnected(stream.connected), [stream.connected])
  const { data: storedMetrics } = useRunMetrics(runId, { enabled: Boolean(runId) })
  // Fetched for a running training too: on returning to the page, history merges with the
  // live stream.
  const { data: storedLogs } = useRunLogs(runId, { enabled: Boolean(runId) })
  const { data: errorLogs } = useRunErrorLogs(runId, failed || postProcessingFailed)
  const { data: checkpoints } = useRunCheckpoints(runId, {
    enabled: Boolean(runId),
    refetchInterval: livePollInterval(isActive, streamConnected, 15000),
  })
  const { data: samples } = useRunSamples(runId)
  const { data: warnings } = useRunWarnings(runId, isActive)
  const { data: runVersions } = useRunVersions(job?.project_id, isCompleted ? runId : undefined)
  const { data: templates } = useTemplates()
  const cancelJob = useCancelJob()
  const deleteJob = useDeleteJob()
  const resumeJob = useResumeJob()
  const protectCheckpoint = useProtectCheckpoint()
  const deleteCheckpoint = useDeleteCheckpoint()

  async function toggleProtection(row: Checkpoint) {
    const protect = !row.is_protected
    try {
      await protectCheckpoint.mutateAsync({ checkpoint: row, protect })
      toast(
        'ok',
        t(protect ? 'training.checkpointProtectedToast' : 'training.checkpointUnprotectedToast', {
          step: row.step,
        }),
      )
    } catch (exception) {
      toast(
        'danger',
        t('training.checkpointProtectFailed', { step: row.step }),
        exception instanceof ApiError ? exception.message : t('errors.unknown'),
      )
    }
  }

  /**
   * Shows why resume, cancel and reproduction-bundle requests were rejected.
   * The `mutateAsync`/`api.get` result used to be uncaught: a rejection
   * (e.g. checkpoint deleted, no permission) was swallowed silently and the
   * button looked like it did nothing.
   */
  function failToast(exception: unknown) {
    toast('danger', exception instanceof ApiError ? exception.message : t('errors.unknown'))
  }

  async function resume(targetJobId: string, checkpointId?: string) {
    try {
      await resumeJob.mutateAsync({ jobId: targetJobId, checkpointId })
      toast('ok', t('training.resumed'))
    } catch (exception) {
      failToast(exception)
    }
  }

  /** Explains the server's rejection code in the UI language; server text for unknown codes. */
  function refusalMessage(exception: unknown): string {
    if (!(exception instanceof ApiError)) return t('errors.unknown')
    if (exception.code === 'checkpoint_protected')
      return t('training.checkpointDeleteProtectedHint')
    if (exception.code === 'checkpoint_best') return t('training.checkpointDeleteBestHint')
    const versions = exception.detail.model_versions
    if (exception.code === 'checkpoint_in_use' && Array.isArray(versions)) {
      return t('training.checkpointDeleteInUse', { versions: versions.join(', ') })
    }
    return exception.message
  }

  async function removeCheckpoint(
    checkpoint: Checkpoint,
    confirmName: string,
    reason: string,
    allowBest = false,
  ) {
    try {
      const result = await deleteCheckpoint.mutateAsync({
        checkpoint,
        confirmName,
        reason,
        allowBest,
      })
      toast('ok', t('training.checkpointDeleted', { step: checkpoint.step }), result.message)
      setDeleteRefusal(null)
      setCheckpointToDelete(null)
    } catch (exception) {
      const message = refusalMessage(exception)
      toast('danger', t('training.checkpointDeleteRefused', { step: checkpoint.step }), message)
      // If the name was mistyped the dialog stays open; for other rejections the
      // reason stays visible above the table (a toast disappears).
      if (exception instanceof ApiError && exception.code === 'confirmation_mismatch') return
      setCheckpointToDelete(null)
      setDeleteRefusal({
        step: checkpoint.step,
        message,
        // The best checkpoint can be deleted on purpose (e.g. space held by a run whose
        // version is archived); it needs a second, explicit confirmation.
        retryBest:
          exception instanceof ApiError && exception.code === 'checkpoint_best'
            ? { checkpoint, confirmName, reason }
            : undefined,
      })
    }
  }

  const metricSeries = useMemo(() => {
    const merged = new Map<string, ChartSeries>()
    for (const series of storedMetrics ?? []) {
      merged.set(series.key, {
        key: series.key,
        label: series.key,
        points: series.points.map((point) => ({ step: point.step, value: point.value })),
      })
    }
    for (const [key, points] of Object.entries(stream.metrics)) {
      const existing = merged.get(key)
      merged.set(key, {
        key,
        label: key,
        points: existing ? [...existing.points, ...points] : points,
      })
    }
    return [...merged.values()]
  }, [storedMetrics, stream.metrics])

  const logs = useMemo(() => mergeLogs(storedLogs, stream.logs), [storedLogs, stream.logs])
  const currentStep = isActive
    ? stream.step || (job?.run?.current_step ?? 0)
    : (job?.run?.current_step ?? 0)
  const totalSteps = stream.totalSteps ?? job?.run?.total_steps ?? null
  const throughput = Object.keys(stream.throughput).length
    ? stream.throughput
    : (job?.run?.throughput_json ?? {})
  const primary = job?.run?.primary_metric ?? job?.primary_metric ?? null
  const usableCheckpoints = orderCheckpoints(checkpoints ?? [])
  const bestCheckpoint = usableCheckpoints[0]
  const patience = earlyStoppingPatience(job?.config_json)
  const endedEarly = stoppedEarly(job?.status, patience, currentStep, totalSteps)
  const savedStep = isActive
    ? null
    : savedModelStep(primary, usableCheckpoints, currentStep, patience)
  // The server filters by `source_run_id`; the client filters too, so another run's
  // version does not show here if an old server ignores the filter.
  const latestVersion = runVersions?.items.find((version) => version.source_run_id === runId)
  const taskType = templates?.find((template) => template.key === job?.template_key)?.task_type

  function evaluateRun() {
    if (latestVersion) {
      setEvaluateTarget({
        versionId: latestVersion.id,
        label: `${latestVersion.model_name ?? ''} v${latestVersion.version_no}`,
      })
    } else if (bestCheckpoint) {
      setEvaluateTarget({
        checkpointId: bestCheckpoint.id,
        label: `${job?.name ?? ''} · step-${bestCheckpoint.step}`,
      })
    }
  }

  const canCreateVersion = canAddVersion && usableCheckpoints.length > 0
  const canEvaluate =
    canEvaluateRun && !job?.is_mock && (Boolean(latestVersion) || Boolean(bestCheckpoint))

  useContextCommands(
    'run-detail',
    job
      ? [
          {
            id: 'compare',
            label: t('palette.compareThisRun'),
            hint: job.name,
            run: () => navigate(`/app/runs/compare?jobs=${job.id}`),
          },
          {
            id: 'evidence',
            label: t('evidence.tab'),
            hint: job.name,
            run: () => setTab('evidence'),
          },
          {
            id: 'report',
            label: t('training.report'),
            hint: job.name,
            run: () => setTab('report'),
          },
          ...(isCompleted && canCreateVersion && !postProcessing
            ? [
                {
                  id: 'create-version',
                  label: t('models.createVersion'),
                  hint: job.name,
                  run: () => setVersionDialog({}),
                },
              ]
            : []),
          ...(isCompleted && canEvaluate
            ? [{ id: 'evaluate', label: t('evaluations.run'), hint: job.name, run: evaluateRun }]
            : []),
          ...(canTrain && isActive
            ? [
                {
                  id: 'cancel',
                  label: t('training.cancel'),
                  hint: job.name,
                  run: () => setCancelOpen(true),
                },
              ]
            : []),
        ]
      : null,
  )

  if (error && !job)
    return <PageError error={error} onRetry={() => void refetch()} className="m-6" asPage />
  if (isLoading || !job) return <LoadingPanel rows={8} className="m-6" />

  const checkpointColumns: Column<Checkpoint>[] = [
    {
      key: 'step',
      header: t('training.checkpointStep'),
      cell: (row) => (
        <span className="flex items-center gap-2 font-mono text-xs">
          {formatNumber(row.step)}
          {row.is_best && <Badge tone="ok">{t('training.checkpointBest')}</Badge>}
          {row.is_protected && <Badge tone="info">{t('training.checkpointProtected')}</Badge>}
        </span>
      ),
    },
    {
      key: 'metric',
      header: t('training.metrics'),
      cell: (row) =>
        row.metric_value !== null ? (
          <span className="font-mono text-2xs">
            {row.metric_key} {formatDecimal(row.metric_value, 5)}
          </span>
        ) : (
          '—'
        ),
    },
    {
      key: 'size',
      header: t('datasets.size'),
      align: 'right',
      cell: (row) => formatBytes(row.size_bytes),
    },
    {
      key: 'created',
      header: t('audit.timestamp'),
      align: 'right',
      cell: (row) => <span className="text-2xs">{formatDateTime(row.created_at)}</span>,
    },
    {
      key: 'actions',
      header: '',
      align: 'right',
      cell: (row) =>
        (canTrain || canAddVersion || canEvaluateRun || canDelete) && (
          <div className="flex justify-end gap-1">
            {/* Version and evaluation from a checkpoint (R4): checkpoints can
                rotate before the run ends, so only on an inactive run and
                on a checkpoint that is not deleted. */}
            {!isActive && !row.deleted_at && (
              <>
                {canAddVersion && (
                  <Button
                    size="sm"
                    variant={row.is_best ? 'secondary' : 'ghost'}
                    onClick={() => setVersionDialog({ checkpointId: row.id })}
                    title={t('models.createVersion')}
                    aria-label={`${t('models.createVersion')} · step-${row.step}`}
                  >
                    <PackagePlus className="h-3.5 w-3.5" />
                  </Button>
                )}
                {canEvaluateRun && !job.is_mock && (
                  <Button
                    size="sm"
                    variant="ghost"
                    onClick={() =>
                      setEvaluateTarget({
                        checkpointId: row.id,
                        label: `${job.name} · step-${row.step}`,
                      })
                    }
                    title={t('evaluations.run')}
                    aria-label={`${t('evaluations.run')} · step-${row.step}`}
                  >
                    <FlaskConical className="h-3.5 w-3.5" />
                  </Button>
                )}
              </>
            )}
            {/* The accessible name says which checkpoint it is: rows had
                dozens of buttons with the same "Korumaya al" name. */}
            {canTrain && (
              <>
                <Button
                  size="sm"
                  variant="ghost"
                  loading={
                    protectCheckpoint.isPending &&
                    protectCheckpoint.variables?.checkpoint.id === row.id
                  }
                  onClick={() => void toggleProtection(row)}
                  title={row.is_protected ? t('training.unprotect') : t('training.protect')}
                  aria-label={`${
                    row.is_protected ? t('training.unprotect') : t('training.protect')
                  } · step-${row.step}`}
                >
                  <ShieldCheck
                    className={row.is_protected ? 'h-3.5 w-3.5 text-info' : 'h-3.5 w-3.5'}
                    aria-hidden
                  />
                </Button>
                <Button
                  size="sm"
                  variant="ghost"
                  onClick={() => void resume(job.id, row.id)}
                  title={t('training.resume')}
                  aria-label={`${t('training.resume')} · step-${row.step}`}
                >
                  <PlayCircle className="h-3.5 w-3.5" />
                </Button>
              </>
            )}
            {/* Delete: `training:delete` (server rule) and on a finished run.
                The server rejects a kept/best/version-linked checkpoint;
                the reason is shown above the table. */}
            {canDelete && !isActive && !row.deleted_at && (
              <Button
                size="sm"
                variant="ghost"
                className="text-danger hover:bg-danger/10"
                onClick={() => {
                  setDeleteRefusal(null)
                  setCheckpointToDelete(row)
                }}
                title={t('training.deleteCheckpoint')}
                aria-label={`${t('training.deleteCheckpoint')} · step-${row.step}`}
              >
                <Trash2 className="h-3.5 w-3.5" aria-hidden />
              </Button>
            )}
          </div>
        ),
    },
  ]

  const groupedSamples = new Map<number, Array<{ prompt: string; output: string }>>()
  for (const sample of samples?.samples ?? []) {
    const list = groupedSamples.get(sample.step) ?? []
    list.push({ prompt: sample.prompt, output: sample.output })
    groupedSamples.set(sample.step, list)
  }

  const resumeButton = canTrain && canResume(job.status, job.error_code) && (
    <Button
      size="sm"
      variant="primary"
      loading={resumeJob.isPending}
      onClick={() => void resume(job.id)}
    >
      <PlayCircle className="h-3.5 w-3.5" />
      {t('training.resume')}
    </Button>
  )

  const throughputValue = throughput.tokens_per_sec
    ? `${formatNumber(Math.round(throughput.tokens_per_sec))}`
    : throughput.audio_seconds_per_sec
      ? `${formatDecimal(throughput.audio_seconds_per_sec, 2)}`
      : throughput.samples_per_sec
        ? `${formatDecimal(throughput.samples_per_sec, 2)}`
        : null
  const throughputUnit = throughput.tokens_per_sec
    ? t('training.tokensPerSec')
    : throughput.audio_seconds_per_sec
      ? t('training.audioSecondsPerSec')
      : t('training.samplesPerSec')

  return (
    <>
      <PageHeader
        title={job.name}
        description={`${job.template_key} · ${job.dataset_name ?? '—'} · ${job.base_model_name ?? '—'}`}
        badge={
          <div className="flex items-center gap-1.5">
            <JobStatusBadge status={job.status} />
            {job.is_mock && <MockBadge />}
            {/* Training backend: an Unsloth run is in a separate image with its own kernels. */}
            {job.training_backend && (
              <Badge
                tone={job.training_backend === 'unsloth' ? 'data' : 'neutral'}
                data-testid="run-training-backend"
                title={t('trainingForm.summary.trainingBackend')}
              >
                {t(`trainingBackend.${job.training_backend}`)}
              </Badge>
            )}
            {isActive && stream.connected && (
              <Badge tone="signal">
                <Radio className="h-3 w-3" />
                {t('app.live')}
              </Badge>
            )}
          </div>
        }
        actions={
          <>
            <Link to="/app/runs">
              <Button size="sm" variant="ghost">
                <ArrowLeft className="h-3.5 w-3.5" />
                {t('app.back')}
              </Button>
            </Link>
            {runId && (
              <Button
                size="sm"
                variant="ghost"
                onClick={async () => {
                  try {
                    const result = await api.get<{ url: string }>(`/v1/runs/${runId}/repro-url`)
                    window.open(result.url, '_blank', 'noopener')
                  } catch (exception) {
                    failToast(exception)
                  }
                }}
              >
                <Download className="h-3.5 w-3.5" />
                {t('training.repro')}
              </Button>
            )}
            {canTrain && isActive && (
              <Button size="sm" variant="danger" onClick={() => setCancelOpen(true)}>
                <Square className="h-3.5 w-3.5" />
                {t('training.cancel')}
              </Button>
            )}
            {resumeButton}
            {/* `training:delete` deletes a finished (cancelled, failed, completed) training. */}
            {canDelete && !isActive && (
              <Button size="sm" variant="danger" onClick={() => setDeleteOpen(true)}>
                <Trash2 className="h-3.5 w-3.5" />
                {t('training.deleteRun')}
              </Button>
            )}
          </>
        }
      />
      <PageBody className="space-y-4">
        {/* Stage rail (R9a): where the run is, at a glance. */}
        <RunStageRail
          stage={stream.stage ?? job.stage}
          status={job.status}
          queuePosition={job.queue_position}
        />

        {failed || postProcessingFailed ? (
          <RunFailureCard
            jobId={job.id}
            status={job.status}
            errorCode={job.error_code}
            errorMessage={job.error_message}
            failure={job.failure}
            errorLines={errorLogs ?? []}
            tail={storedLogs ?? []}
            canTrain={canTrain}
            onShowLogs={() => setTab('logs')}
            extraActions={job.status === 'cancelled' ? undefined : resumeButton}
          />
        ) : (
          job.error_message && (
            <Alert
              tone={isCompleted ? 'warn' : 'danger'}
              title={t(`training.errorCodes.${job.error_code}` as never)}
            >
              <FailureDetails failure={job.failure} errorMessage={job.error_message} />
            </Alert>
          )
        )}
        <RunWarningAlerts events={warnings} />
        {job.run?.auto_downscaled && (
          <Alert tone="warn" title={t('training.autoDownscaled')}>
            {job.run.downscale_note ?? t('training.autoDownscaledHint')}
          </Alert>
        )}
        <OverfitAlert
          series={metricSeries}
          earlyStoppingPatience={Number(job.config_json?.early_stopping_patience ?? 0)}
        />
        <InstructionGuardAlert series={metricSeries} config={job.config_json} />
        {job.queue_position !== null && (
          <Alert tone="info">
            {t('training.queuePosition')}: {job.queue_position}
          </Alert>
        )}

        {job.run && ['completed', 'failed', 'cancelled'].includes(job.status) && (
          <RunSummaryStrip runId={job.run.id} usage={job.run.resource_usage} />
        )}

        {isCompleted && (
          /* Next step (R2): with no version "Versiyon olustur" is primary;
             with a version "Degerlendir" is primary. */
          <NextStepsStrip
            hint={
              job.is_mock
                ? t('flows.nextSteps.mockHint')
                : postProcessing && !latestVersion
                  ? t('flows.nextSteps.postProcessing')
                  : usableCheckpoints.length === 0
                    ? t('flows.createVersion.noCheckpoint')
                    : undefined
            }
          >
            {latestVersion ? (
              <Link to={`/app/models/versions/${latestVersion.id}`}>
                <Button size="sm" variant="secondary">
                  <Boxes className="h-3.5 w-3.5" />
                  {latestVersion.model_name} v{latestVersion.version_no}
                </Button>
              </Link>
            ) : (
              canCreateVersion &&
              !postProcessing && (
                <Button size="sm" variant="primary" onClick={() => setVersionDialog({})}>
                  <PackagePlus className="h-3.5 w-3.5" />
                  {t('models.createVersion')}
                </Button>
              )
            )}
            {canEvaluate && (
              <Button
                size="sm"
                variant={latestVersion ? 'primary' : 'secondary'}
                onClick={evaluateRun}
              >
                <FlaskConical className="h-3.5 w-3.5" />
                {t('flows.nextSteps.evaluate')}
              </Button>
            )}
            <Link to={`/app/runs/compare?jobs=${job.id}`}>
              <Button size="sm" variant="ghost">
                <GitCompareArrows className="h-3.5 w-3.5" />
                {t('training.compare')}
              </Button>
            </Link>
            {canExport && latestVersion && !job.is_mock && (
              <Link to={`/app/models/versions/${latestVersion.id}?action=export`}>
                <Button size="sm" variant="ghost">
                  <PackageOpen className="h-3.5 w-3.5" />
                  {t('exports.create')}
                </Button>
              </Link>
            )}
          </NextStepsStrip>
        )}

        <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
          <Stat
            label={t('training.step')}
            value={
              <>
                {formatNumber(currentStep)}
                {totalSteps ? (
                  <span className="text-sm text-ink-faint"> / {formatNumber(totalSteps)}</span>
                ) : null}
              </>
            }
            hint={
              <span className="flex flex-col gap-1">
                <Progress
                  value={currentStep}
                  max={totalSteps ?? Math.max(1, currentStep)}
                  tone="signal"
                />
                {endedEarly && (
                  <span data-testid="stopped-early">
                    {t('runDetail.stoppedEarly', { patience })}
                  </span>
                )}
              </span>
            }
          />
          {isActive ? (
            <>
              <Stat
                label={t('training.eta')}
                value={formatDuration(stream.etaSeconds ?? job.run?.eta_seconds)}
                hint={
                  <span className="flex items-center gap-1">
                    <Timer className="h-3 w-3" />
                    {t('training.epoch')}{' '}
                    {formatDecimal(stream.epoch || (job.run?.current_epoch ?? 0), 2)}
                  </span>
                }
              />
              <Stat
                label={t('training.throughput')}
                value={<span className="text-lg">{throughputValue ?? '—'}</span>}
                hint={throughputUnit}
              />
            </>
          ) : (
            /* On a finished run "Tahmini kalan 0 sn" was meaningless: total time and
               the primary metric are shown (R9a). */
            <>
              <Stat
                label={t('flows.stats.totalDuration')}
                value={formatDuration(job.run?.duration_seconds)}
                hint={
                  <span className="flex items-center gap-1">
                    <Timer className="h-3 w-3" />
                    {throughputValue
                      ? `${throughputValue} ${throughputUnit}`
                      : t('runDetail.notMeasured')}
                  </span>
                }
              />
              <Stat
                label={t('flows.stats.primaryMetric')}
                value={
                  primary ? (
                    formatDecimal(primary.value, 4)
                  ) : (
                    <span className="text-lg text-ink-faint">{t('runDetail.notMeasured')}</span>
                  )
                }
                hint={
                  primary ? (
                    <span className="flex flex-col gap-0.5">
                      <span>
                        {metricLabel(primary.key)} ·{' '}
                        {primary.lower_is_better
                          ? t('flows.metrics.lowerBetter')
                          : t('flows.metrics.higherBetter')}
                      </span>
                      {savedStep !== null && (
                        <span data-testid="saved-model-step">
                          {t('runDetail.savedModelStep', { step: formatNumber(savedStep) })}
                        </span>
                      )}
                    </span>
                  ) : undefined
                }
                tone={primary ? 'signal' : undefined}
              />
            </>
          )}
          <Stat
            label={
              UNIFIED_PEAK_KINDS.has(peakKind ?? '')
                ? t('training.peakMemory')
                : t('training.peakVram')
            }
            // The peak value is the run's record; the last telemetry sample (current
            // usage) used to be shown as "peak".
            value={formatVram(job.run?.peak_vram_mb ?? null)}
            hint={
              <span className="flex flex-col gap-0.5">
                {peakKind && (
                  <span data-testid="peak-kind" title={peakLabel ?? undefined}>
                    {t(`training.peakMemoryKinds.${peakKind}` as never, {
                      defaultValue: peakLabel ?? '',
                    })}
                  </span>
                )}
                {isActive && stream.telemetry.at(-1)?.vram_used_mb != null && (
                  <span data-testid="current-memory">
                    {t('training.currentMemory', {
                      value: formatVram(stream.telemetry.at(-1)?.vram_used_mb ?? null),
                    })}
                  </span>
                )}
                <span className="flex items-center gap-1">
                  <Zap className="h-3 w-3" />
                  {job.run?.avg_gpu_utilization == null
                    ? '—'
                    : formatPercent(job.run.avg_gpu_utilization / 100, 0)}{' '}
                  {t('training.avgUtilization').toLowerCase()}
                </span>
                {job.run?.peak_host_ram_mb != null && (
                  <span data-testid="peak-host-ram">
                    {t('training.peakHostRam', { value: formatVram(job.run.peak_host_ram_mb) })}
                  </span>
                )}
              </span>
            }
            tone="signal"
          />
        </div>

        <Tabs
          active={tab}
          onChange={setTab}
          // Progressive disclosure: the three tabs needed for a decision up front, raw
          // records one click deeper. Seven tabs stood with equal weight.
          tabs={[
            { key: 'live', label: t('training.metrics') },
            { key: 'evidence', label: t('evidence.tab') },
            { key: 'report', label: t('training.report') },
          ]}
          secondary={[
            { key: 'logs', label: t('training.logs') },
            { key: 'checkpoints', label: t('training.checkpoints') },
            { key: 'samples', label: t('training.samples') },
            { key: 'config', label: t('training.config') },
          ]}
          moreLabel={t('runDetail.more')}
        />

        {tab === 'live' && (
          <div className="grid gap-4 lg:grid-cols-2">
            {/* Grouped charts (R8a): primary metric first, system
                counters in a separate, collapsed group. */}
            <RunMetricPanels series={metricSeries} primary={primary} xLabel={t('training.step')} />

            <Panel className="lg:col-span-2">
              <PanelHeader
                title={t('training.vramTimeSeries')}
                description={
                  stream.telemetry.at(-1)?.host_ram_used_mb
                    ? `${t('training.hostRam')}: ${formatVram(stream.telemetry.at(-1)!.host_ram_used_mb)}`
                    : undefined
                }
              />
              <PanelBody>
                {stream.telemetry.length > 1 ? (
                  <VramTimeSeries
                    data={stream.telemetry}
                    capacityMb={stream.telemetry.at(-1)?.vram_total_mb ?? null}
                  />
                ) : job.vram_estimate_json?.total_mb ? (
                  <VramGauge estimate={job.vram_estimate_json} />
                ) : (
                  <EmptyState title={t('app.empty')} />
                )}
              </PanelBody>
            </Panel>
          </div>
        )}

        {tab === 'logs' && (
          <Panel>
            <LogViewer
              lines={logs}
              autoScroll={autoScroll}
              onAutoScrollChange={setAutoScroll}
              height={520}
            />
          </Panel>
        )}

        {tab === 'checkpoints' && (
          <div className="space-y-3">
            {deleteRefusal && (
              <Alert
                tone="danger"
                title={t('training.checkpointDeleteRefused', { step: deleteRefusal.step })}
                actions={
                  <>
                    {deleteRefusal.retryBest && (
                      <Button
                        size="sm"
                        variant="danger"
                        loading={deleteCheckpoint.isPending}
                        onClick={() => {
                          const retry = deleteRefusal.retryBest
                          if (retry)
                            void removeCheckpoint(
                              retry.checkpoint,
                              retry.confirmName,
                              retry.reason,
                              true,
                            )
                        }}
                      >
                        {t('training.checkpointDeleteBestForce')}
                      </Button>
                    )}
                    <Button size="sm" variant="ghost" onClick={() => setDeleteRefusal(null)}>
                      {t('app.close')}
                    </Button>
                  </>
                }
              >
                {deleteRefusal.message}
              </Alert>
            )}
            <Panel>
              <DataTable
                columns={checkpointColumns}
                rows={checkpoints ?? []}
                rowKey={(row) => row.id}
                empty={<EmptyState title={t('app.empty')} />}
              />
            </Panel>
          </div>
        )}

        {tab === 'samples' && (
          <div className="space-y-4">
            {groupedSamples.size === 0 ? (
              <Panel>
                <EmptyState title={t('training.samplesEmpty')} />
              </Panel>
            ) : (
              [...groupedSamples.entries()]
                .sort((a, b) => a[0] - b[0])
                .map(([step, items]) => (
                  <Panel key={step}>
                    <PanelHeader title={`${t('training.step')} ${formatNumber(step)}`} />
                    <PanelBody className="space-y-3">
                      {items.map((item, index) => (
                        <div
                          key={index}
                          className="rounded-panel border border-line bg-surface-sunken p-3"
                        >
                          <p className="label-caps">{t('training.samplePrompt')}</p>
                          <p className="mt-1 whitespace-pre-wrap text-xs text-ink-muted">
                            {item.prompt}
                          </p>
                          <p className="label-caps mt-3">{t('training.sampleOutput')}</p>
                          <p className="mt-1 whitespace-pre-wrap font-mono text-2xs leading-relaxed text-ink">
                            {item.output}
                          </p>
                        </div>
                      ))}
                    </PanelBody>
                  </Panel>
                ))
            )}
          </div>
        )}

        {tab === 'config' && (
          <div className="grid gap-4 lg:grid-cols-2">
            <Panel>
              <PanelHeader title={t('app.details')} />
              <PanelBody>
                <KeyValue
                  items={[
                    { label: t('training.template'), value: <Code>{job.template_key}</Code> },
                    { label: t('training.seed'), value: job.run?.seed ?? '—' },
                    {
                      label: t('training.duration'),
                      value: formatDuration(job.run?.duration_seconds),
                    },
                    {
                      label: t('training.mlflowRun'),
                      value: <Code>{job.run?.mlflow_run_id ?? '—'}</Code>,
                    },
                    {
                      label: t('infrastructure.provider'),
                      value: <Code>{job.provider_kind}</Code>,
                    },
                    // On machines with more than one GPU, the run's card and request.
                    ...(gpuDevices?.multi_gpu
                      ? [
                          {
                            label: t('gpuDevices.label'),
                            value: runDeviceText(job, gpuDevices.devices, t),
                          },
                        ]
                      : []),
                    { label: t('audit.timestamp'), value: formatDateTime(job.created_at) },
                  ]}
                />
              </PanelBody>
            </Panel>
            <Panel>
              <PanelHeader title={t('training.config')} />
              <PanelBody>
                <pre className="max-h-96 overflow-auto font-mono text-2xs leading-relaxed text-ink-muted">
                  {JSON.stringify(job.config_json, null, 2)}
                </pre>
              </PanelBody>
            </Panel>
          </div>
        )}

        {tab === 'evidence' &&
          (job.run ? (
            <RunEvidenceTab runId={job.run.id} />
          ) : (
            <EmptyState title={t('training.notStarted')} />
          ))}

        {tab === 'report' &&
          (job.run ? (
            <RunReportTab runId={job.run.id} usage={job.run.resource_usage} />
          ) : (
            // A job waiting in the queue has not produced a run yet; the reason is
            // stated instead of a silent empty screen.
            <EmptyState title={t('training.notStarted')} />
          ))}
      </PageBody>

      <ConfirmDeleteDialog
        open={cancelOpen}
        onClose={() => setCancelOpen(false)}
        title={t('training.cancel')}
        description={t('training.cancelWarning')}
        expectedName={job.name}
        requireReason
        loading={cancelJob.isPending}
        onConfirm={async (_name, reason) => {
          // On a rejected cancel the dialog and the typed reason are kept; the reason is reported.
          try {
            await cancelJob.mutateAsync({ jobId: job.id, reason })
            toast('info', t('training.cancelled'))
            setCancelOpen(false)
            void refetch()
          } catch (exception) {
            failToast(exception)
          }
        }}
      />

      <ConfirmDeleteDialog
        open={deleteOpen}
        onClose={() => setDeleteOpen(false)}
        title={t('training.deleteRun')}
        description={t('training.deleteRunWarning')}
        expectedName={job.name}
        loading={deleteJob.isPending}
        onConfirm={async (confirmName, reason) => {
          try {
            await deleteJob.mutateAsync({
              jobId: job.id,
              confirmName,
              reason: reason || undefined,
            })
            toast('ok', t('training.runDeleted'))
            setDeleteOpen(false)
            navigate('/app/runs')
          } catch (error) {
            toast('danger', error instanceof ApiError ? error.message : t('errors.unknown'))
          }
        }}
      />

      <ConfirmDeleteDialog
        open={checkpointToDelete !== null}
        onClose={() => setCheckpointToDelete(null)}
        title={t('training.deleteCheckpoint')}
        description={[
          t('training.checkpointDeleteConsequence'),
          checkpointToDelete?.is_protected ? t('training.checkpointDeleteProtectedHint') : '',
          checkpointToDelete?.is_best ? t('training.checkpointDeleteBestHint') : '',
          t('training.deleteCheckpointWarning', { step: checkpointToDelete?.step ?? '' }),
        ]
          .filter(Boolean)
          .join(' ')}
        expectedName={checkpointToDelete ? `step-${checkpointToDelete.step}` : ''}
        loading={deleteCheckpoint.isPending}
        onConfirm={(confirmName, reason) => {
          if (checkpointToDelete) void removeCheckpoint(checkpointToDelete, confirmName, reason)
        }}
      />

      <CreateVersionDialog
        open={versionDialog !== null}
        onClose={() => setVersionDialog(null)}
        jobId={job.id}
        checkpointId={versionDialog?.checkpointId}
      />

      <StartEvaluationDialog
        open={evaluateTarget !== null}
        onClose={() => setEvaluateTarget(null)}
        projectId={job.project_id}
        versionId={evaluateTarget?.versionId}
        checkpointId={evaluateTarget?.checkpointId}
        targetLabel={evaluateTarget?.label}
        taskType={taskType}
      />
    </>
  )
}

/**
 * Run report and resource consumption.
 *
 * The resource summary is derived from recorded fields; no new measurement is made.
 * Energy is reported as a total only when telemetry covers nearly the whole
 * run — measuring 5% of the run and stating the whole is presenting an
 * unmeasured value as measured.
 */
function RunReportTab({ runId, usage }: { runId: string; usage?: ResourceUsage }) {
  const { t } = useTranslation()
  const { data, isLoading, error, refetch } = useRunReport(runId)
  const energy = usage?.energy

  const energyReason =
    energy?.reason === 'power_not_reported'
      ? t('training.energyPowerNotReported')
      : energy?.reason === 'partial_coverage'
        ? t('training.energyPartialCoverage', {
            percent: Math.round((energy.coverage_ratio ?? 0) * 100),
          })
        : energy?.reason === 'no_continuous_window'
          ? t('training.energyNoWindow')
          : energy?.reason === 'run_in_progress'
            ? t('training.energyRunInProgress')
            : energy?.reason === 'telemetry_exceeds_run'
              ? t('training.energyTelemetryExceedsRun')
              : undefined

  function download() {
    if (!data) return
    const blob = new Blob([data.markdown], { type: 'text/markdown;charset=utf-8' })
    const url = URL.createObjectURL(blob)
    const link = document.createElement('a')
    link.href = url
    link.download = `kosu-${runId.slice(0, 8)}.md`
    link.click()
    URL.revokeObjectURL(url)
  }

  return (
    <div className="space-y-4">
      {usage && (
        <Panel>
          <PanelHeader title={t('training.resources')} />
          <PanelBody>
            <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
              <Stat
                label={t('training.gpuHours')}
                value={usage.gpu_hours == null ? '—' : formatDecimal(usage.gpu_hours, 4)}
                hint={formatDuration(usage.duration_seconds)}
              />
              <Stat
                label={t('training.totalTokens')}
                value={usage.total_tokens == null ? '—' : formatNumber(usage.total_tokens)}
                hint={usage.total_tokens == null ? undefined : t('training.totalTokensHint')}
              />
              <Stat
                label={t('training.totalFlops')}
                value={
                  usage.total_flops == null
                    ? '—'
                    : `${formatDecimal(usage.total_flops / 1e12, 1)} TFLOP`
                }
              />
              <Stat
                label={t('training.energy')}
                value={
                  energy?.measured && energy.kwh != null
                    ? `${formatDecimal(energy.kwh, 4)} kWh`
                    : t('training.energyNotMeasured')
                }
                hint={
                  energy?.measured && energy.carbon
                    ? `${formatDecimal(energy.carbon.grams_co2e, 1)} gCO₂e · ${t(
                        'training.carbonHint',
                        {
                          region: energy.carbon.region,
                          intensity: energy.carbon.intensity_g_per_kwh,
                          year: energy.carbon.as_of,
                        },
                      )}`
                    : energyReason
                }
                tone={energy?.measured ? 'signal' : undefined}
              />
            </div>
          </PanelBody>
        </Panel>
      )}

      <Panel>
        <PanelHeader
          title={t('training.reportTitle')}
          description={t('training.reportHint')}
          actions={
            <Button size="sm" variant="ghost" disabled={!data} onClick={download}>
              <Download className="h-3.5 w-3.5" />
              {t('training.reportDownload')}
            </Button>
          }
        />
        <PanelBody>
          {isLoading ? (
            <LoadingPanel rows={8} />
          ) : error && !data ? (
            // If the report cannot be fetched it says why; it used to just say "empty".
            <PageError error={error} onRetry={() => void refetch()} />
          ) : (
            <pre className="whitespace-pre-wrap font-mono text-2xs leading-relaxed text-ink-muted">
              {data?.markdown ?? t('app.empty')}
            </pre>
          )}
        </PanelBody>
      </Panel>
    </div>
  )
}

/** The run's card: "GPU 1 · RTX 3060 (Otomatik)"; the request if not placed yet. */
function runDeviceText(job: JobDetail, devices: GpuDevice[], t: TFunction): string {
  const placed = job.run?.device_index ?? null
  const requested = job.requested_device_index ?? null
  const mode = requested === null ? t('gpuDevices.autoShort') : t('gpuDevices.pinned')
  const index = placed ?? requested
  if (index === null) return t('gpuDevices.notPlaced')
  const name = devices.find((device) => device.index === index)?.name
  const card = [t('gpuDevices.card', { index }), name].filter(Boolean).join(' · ')
  return placed === null ? `${card} (${t('gpuDevices.waiting')})` : `${card} (${mode})`
}
