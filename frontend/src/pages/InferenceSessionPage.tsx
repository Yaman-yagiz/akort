import { ArrowLeft, Copy, FileArchive, FileCheck2, RotateCcw, Square, Trash2 } from 'lucide-react'
import { useState } from 'react'
import { useTranslation } from 'react-i18next'
import { Link, useNavigate, useParams } from 'react-router-dom'
import { ConfirmDeleteDialog } from '@/components/domain/ConfirmDialog'
import { FailureDetails } from '@/components/domain/FailureDetails'
import { InferenceBenchmarks } from '@/components/domain/InferenceBenchmarks'
import { InferencePlayground } from '@/components/domain/InferencePlayground'
import { PageError } from '@/components/domain/PageError'
import { InstructionProbePanel } from '@/components/domain/InstructionProbePanel'
import { PoolingPlayground } from '@/components/domain/PoolingPlayground'
import { SessionQueueNote } from '@/components/domain/SessionQueueNote'
import { StartEvaluationDialog } from '@/components/domain/StartEvaluationDialog'
import { PageBody, PageHeader } from '@/components/layout/AppShell'
import {
  Alert,
  Badge,
  Button,
  LoadingPanel,
  Panel,
  PanelBody,
  PanelHeader,
  Tabs,
  toast,
} from '@/components/ui'
import { KeyValue } from '@/components/ui/table'
import {
  useDeleteInferenceSession,
  useGpuDevices,
  useInferenceLogs,
  useInferenceSession,
  useRelaunchInferenceSession,
  useStopInferenceSession,
} from '@/hooks/queries'
import { ApiError, api } from '@/lib/api'
import { copyText } from '@/lib/clipboard'
import { formatDateTime, formatNumber, formatPercent } from '@/lib/format'
import {
  ACTIVE_STATUSES,
  TERMINAL_STATUSES,
  TRANSITIONAL_STATUSES,
  accessSnippets,
  endpointUrl,
  engineKey,
} from '@/lib/inference'
import { useAuthStore } from '@/store/auth'
import type { InferenceEngineDecision, InferenceSession } from '@/lib/types'
import { InferenceStatusBadge, SessionRemaining } from './InferencePage'

type TabKey = 'playground' | 'probe' | 'benchmark' | 'access' | 'engine'

/** A sub-value of the session; written as JSON if it is an array or a dictionary. */
function configValue(value: unknown): string {
  if (value === null || value === undefined) return '—'
  if (typeof value === 'boolean') return value ? 'true' : 'false'
  return String(value)
}

export default function InferenceSessionPage() {
  const { t } = useTranslation()
  const navigate = useNavigate()
  const { sessionId } = useParams<{ sessionId: string }>()
  const query = useInferenceSession(sessionId)
  const session = query.data
  // Stopping, restarting and deleting need `inference:run`; evaluation needs `evaluation:run`.
  const canRun = useAuthStore((state) => state.can('inference:run', session?.project_id))
  const canEvaluate = useAuthStore((state) => state.can('evaluation:run', session?.project_id))
  // The card row only on a machine with more than one GPU (services/gpu_devices).
  const { data: gpuDevices } = useGpuDevices()
  const live = Boolean(session && ACTIVE_STATUSES.has(session.status))
  const logs = useInferenceLogs(sessionId, live)
  const stop = useStopInferenceSession()
  const relaunch = useRelaunchInferenceSession()
  const remove = useDeleteInferenceSession()
  const [tab, setTab] = useState<TabKey>('playground')
  const [deleting, setDeleting] = useState(false)
  const [evaluating, setEvaluating] = useState(false)
  const [downloading, setDownloading] = useState(false)

  if (query.isError) return <PageError error={query.error} onRetry={query.refetch} asPage />
  if (!session) return <LoadingPanel rows={8} className="m-6" />

  const now = query.dataUpdatedAt || Date.now()
  const ready = session.status === 'ready'
  // An embedding / reranking session does not generate text: testing instead of chat;
  // instruction testing, capacity measurement and evaluation need a text-generating session.
  const pooling = session.engine === 'pooling'
  const terminal = TERMINAL_STATUSES.has(session.status)
  const stoppable = ACTIVE_STATUSES.has(session.status) && session.status !== 'stopping'

  async function requestStop() {
    try {
      await stop.mutateAsync(session!.id)
      toast('ok', t('inference.detail.stopRequested'))
    } catch (exception) {
      toast('danger', exception instanceof ApiError ? exception.message : t('errors.unknown'))
    }
  }

  async function requestRelaunch() {
    try {
      const created = await relaunch.mutateAsync(session!.id)
      toast('ok', t('inference.detail.relaunched'))
      navigate(`/app/inference/${created.id}`)
    } catch (exception) {
      toast('danger', exception instanceof ApiError ? exception.message : t('errors.unknown'))
    }
  }

  async function downloadReport() {
    setDownloading(true)
    try {
      const blob = await api.blob(`/v1/inference/sessions/${session!.id}/report`)
      const url = URL.createObjectURL(blob)
      const link = document.createElement('a')
      link.href = url
      link.download = `inference-${session!.served_model_name}-${session!.id.slice(0, 8)}.zip`
      link.click()
      URL.revokeObjectURL(url)
    } catch (exception) {
      toast('danger', exception instanceof ApiError ? exception.message : t('errors.unknown'))
    } finally {
      setDownloading(false)
    }
  }

  return (
    <>
      <PageHeader
        title={session.name}
        description={session.source_json?.label}
        badge={<InferenceStatusBadge status={session.status} />}
        actions={
          <>
            <Button size="sm" variant="ghost" onClick={() => navigate('/app/inference')}>
              <ArrowLeft className="h-3.5 w-3.5" aria-hidden />
              {t('inference.detail.back')}
            </Button>
            {canEvaluate && ready && !pooling && (
              <Button size="sm" variant="secondary" onClick={() => setEvaluating(true)}>
                <FileCheck2 className="h-3.5 w-3.5" aria-hidden />
                {t('inference.detail.evaluate')}
              </Button>
            )}
            <Button
              size="sm"
              variant="secondary"
              loading={downloading}
              onClick={() => void downloadReport()}
            >
              <FileArchive className="h-3.5 w-3.5" aria-hidden />
              {t('inference.detail.report')}
            </Button>
            {canRun && stoppable && (
              <Button
                size="sm"
                variant="secondary"
                loading={stop.isPending}
                onClick={() => void requestStop()}
              >
                <Square className="h-3.5 w-3.5" aria-hidden />
                {t('inference.detail.stop')}
              </Button>
            )}
            {canRun && terminal && (
              <Button
                size="sm"
                variant="secondary"
                loading={relaunch.isPending}
                onClick={() => void requestRelaunch()}
              >
                <RotateCcw className="h-3.5 w-3.5" aria-hidden />
                {t('inference.relaunch')}
              </Button>
            )}
            {canRun && terminal && (
              <Button size="sm" variant="danger" onClick={() => setDeleting(true)}>
                <Trash2 className="h-3.5 w-3.5" aria-hidden />
                {t('inference.detail.delete')}
              </Button>
            )}
          </>
        }
      />
      <PageBody className="space-y-4">
        {session.status === 'queued' && (
          <Alert tone="info">
            <p>{t('inference.detail.queued')}</p>
            <SessionQueueNote session={session} />
          </Alert>
        )}
        {session.status === 'starting' && (
          <Alert tone="info">{t('inference.detail.starting')}</Alert>
        )}
        {session.status === 'failed' && (session.failure || session.error_message) && (
          <Alert tone="danger" title={t('inference.detail.failed')}>
            <FailureDetails failure={session.failure} errorMessage={session.error_message} />
          </Alert>
        )}

        <Panel>
          <PanelBody>
            <KeyValue
              columns={3}
              items={[
                {
                  label: t('inference.detail.model'),
                  value: (
                    <span className="font-mono text-xs">{session.source_json?.label ?? '—'}</span>
                  ),
                },
                ...(session.source_json?.weights
                  ? [
                      {
                        label: t('inference.detail.weights'),
                        value: (
                          <span
                            title={
                              session.source_json.merged_prefix ??
                              session.source_json.checkpoint_prefix ??
                              undefined
                            }
                          >
                            {t(`inference.detail.weightKinds.${session.source_json.weights}`)}
                          </span>
                        ),
                      },
                    ]
                  : []),
                {
                  label: t('inference.detail.engine'),
                  value: (
                    <span className="flex flex-wrap items-center gap-1.5">
                      <Badge tone="outline">
                        {t(`inference.engines.${engineKey(session.engine)}` as never)}
                      </Badge>
                      {session.source_json?.engine_decision && (
                        <span className="text-2xs text-ink-muted">
                          {engineReason(session.source_json.engine_decision, t)}
                        </span>
                      )}
                    </span>
                  ),
                },
                {
                  label: t('inference.detail.servedName'),
                  value: <span className="font-mono text-xs">{session.served_model_name}</span>,
                },
                {
                  label: t('inference.detail.memory'),
                  value:
                    session.memory_fraction > 0
                      ? formatPercent(session.memory_fraction, 0)
                      : t('inference.detail.memoryNone'),
                },
                ...(gpuDevices?.multi_gpu && session.device_index != null
                  ? [
                      {
                        label: t('gpuDevices.label'),
                        value: [
                          t('gpuDevices.card', { index: session.device_index }),
                          gpuDevices.devices.find((item) => item.index === session.device_index)
                            ?.name,
                        ]
                          .filter(Boolean)
                          .join(' · ')
                          .concat(
                            ` (${
                              session.requested_device_index == null
                                ? t('gpuDevices.autoShort')
                                : t('gpuDevices.pinned')
                            })`,
                          ),
                      },
                    ]
                  : []),
                {
                  label: t('inference.detail.loadSeconds'),
                  value:
                    session.load_seconds === null
                      ? '—'
                      : t('inference.detail.seconds', {
                          seconds: formatNumber(Math.round(session.load_seconds)),
                        }),
                },
                {
                  label: t('inference.detail.remaining'),
                  value: <SessionRemaining session={session} now={now} />,
                },
                { label: t('inference.detail.readyAt'), value: formatDateTime(session.ready_at) },
                {
                  label: t('inference.detail.expiresAt'),
                  value: formatDateTime(session.expires_at),
                },
                {
                  label: t('inference.detail.ttl'),
                  value: t('inference.detail.minutes', { minutes: session.ttl_minutes }),
                },
              ]}
            />
          </PanelBody>
        </Panel>

        <Tabs
          active={tab}
          onChange={(key) => setTab(key as TabKey)}
          tabs={
            pooling
              ? [
                  { key: 'playground', label: t('inference.detail.tabs.check') },
                  { key: 'access', label: t('inference.detail.tabs.access') },
                  { key: 'engine', label: t('inference.detail.tabs.engine') },
                ]
              : [
                  { key: 'playground', label: t('inference.detail.tabs.playground') },
                  { key: 'probe', label: t('inference.detail.tabs.probe') },
                  { key: 'benchmark', label: t('inference.detail.tabs.benchmark') },
                  { key: 'access', label: t('inference.detail.tabs.access') },
                  { key: 'engine', label: t('inference.detail.tabs.engine') },
                ]
          }
        />

        {tab === 'playground' &&
          (pooling ? (
            <PoolingPlayground session={session} />
          ) : (
            <InferencePlayground session={session} />
          ))}
        {tab === 'probe' && !pooling && <InstructionProbePanel session={session} />}
        {tab === 'benchmark' && !pooling && <InferenceBenchmarks session={session} />}
        {tab === 'access' && <AccessPanel session={session} />}
        {tab === 'engine' && (
          <div className="grid gap-4 lg:grid-cols-[20rem_1fr]">
            <Panel>
              <PanelHeader title={t('inference.detail.config')} />
              <PanelBody>
                <dl className="space-y-1.5 text-2xs">
                  {Object.entries(session.config_json ?? {}).map(([key, value]) => (
                    <div key={key} className="flex justify-between gap-3">
                      <dt className="font-mono text-ink-muted">{key}</dt>
                      <dd className="font-mono text-ink">{configValue(value)}</dd>
                    </div>
                  ))}
                </dl>
              </PanelBody>
            </Panel>
            <Panel>
              <PanelHeader
                title={t('inference.detail.logs')}
                description={
                  TRANSITIONAL_STATUSES.has(session.status) || ready
                    ? t('inference.detail.logsLive')
                    : undefined
                }
              />
              <PanelBody>
                {logs.data?.log_tail ? (
                  <pre
                    translate="no"
                    className="max-h-112 overflow-auto whitespace-pre-wrap wrap-break-word rounded-panel border border-line bg-surface-sunken p-2 font-mono text-2xs leading-relaxed text-ink-muted"
                  >
                    {logs.data.log_tail}
                  </pre>
                ) : (
                  <p className="text-xs text-ink-faint">{t('inference.detail.noLogs')}</p>
                )}
              </PanelBody>
            </Panel>
          </div>
        )}
      </PageBody>

      <ConfirmDeleteDialog
        open={deleting}
        onClose={() => setDeleting(false)}
        title={t('inference.detail.deleteTitle')}
        description={t('inference.detail.deleteDescription')}
        expectedName={session.name}
        loading={remove.isPending}
        onConfirm={async (confirmName, reason) => {
          try {
            await remove.mutateAsync({
              id: session.id,
              confirm_name: confirmName,
              reason: reason || undefined,
            })
            toast('ok', t('inference.detail.deleted'))
            navigate('/app/inference')
          } catch (exception) {
            toast('danger', exception instanceof ApiError ? exception.message : t('errors.unknown'))
          }
        }}
      />
      <StartEvaluationDialog
        open={evaluating}
        onClose={() => setEvaluating(false)}
        projectId={session.project_id}
        inferenceSessionId={session.id}
        targetLabel={`${session.name} · ${session.source_json?.label ?? ''}`}
        taskType="llm-sft"
      />
    </>
  )
}

function AccessPanel({ session }: { session: InferenceSession }) {
  const { t } = useTranslation()
  const baseUrl = endpointUrl(session, window.location.origin)
  const poolingMode =
    session.engine === 'pooling'
      ? session.source_json?.pooling_mode === 'rerank'
        ? 'rerank'
        : 'embed'
      : undefined
  const snippets = accessSnippets(baseUrl, session.served_model_name, poolingMode)

  async function copy(text: string) {
    const ok = await copyText(text)
    toast(ok ? 'ok' : 'warn', ok ? t('inference.access.copied') : t('inference.access.copyFailed'))
  }

  const block = (label: string, text: string) => (
    <div className="space-y-1">
      <div className="flex items-center justify-between">
        <p className="label-caps">{label}</p>
        <Button size="sm" variant="ghost" onClick={() => void copy(text)}>
          <Copy className="h-3.5 w-3.5" aria-hidden />
          {t('inference.access.copy')}
        </Button>
      </div>
      <pre
        translate="no"
        className="overflow-x-auto whitespace-pre-wrap break-all rounded-panel border border-line bg-surface-sunken p-2 font-mono text-2xs leading-relaxed text-ink"
      >
        {text}
      </pre>
    </div>
  )

  return (
    <Panel>
      <PanelHeader
        title={t('inference.access.title')}
        description={t('inference.access.description', { scope: 'training:write' })}
      />
      <PanelBody className="space-y-4">
        {/* The full address is copied; the shortened cell is no use here. */}
        {block('base_url', baseUrl)}
        {block('model', session.served_model_name)}
        <Alert tone="info">
          {t('inference.access.tokenHint')}{' '}
          <Link to="/app/settings" className="text-signal hover:underline">
            {t('inference.access.tokensLink')}
          </Link>
        </Alert>
        {block('curl', snippets.curl)}
        {block(
          poolingMode === 'rerank'
            ? t('inference.access.pythonHttpx')
            : t('inference.access.python'),
          snippets.python,
        )}
        <p className="text-2xs text-ink-faint">
          {poolingMode ? t('inference.access.poolingLimits') : t('inference.access.limits')}
        </p>
      </PanelBody>
    </Panel>
  )
}

/** The readable reason for the engine decision (`inference.engineReasons.<kod>`). */
function engineReason(
  decision: InferenceEngineDecision,
  t: (key: never, options?: never) => string,
): string {
  const vllm = decision.measured.vllm
  const trt = decision.measured['tensorrt-llm']
  return t(
    `inference.engineReasons.${decision.reason}` as never,
    {
      concurrency: decision.compared_at ?? vllm?.concurrency ?? '',
      vllm: vllm ? formatNumber(Math.round(vllm.tok_s)) : '—',
      trt: trt ? formatNumber(Math.round(trt.tok_s)) : '—',
    } as never,
  )
}
