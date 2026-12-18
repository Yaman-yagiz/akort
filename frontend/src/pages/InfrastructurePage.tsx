import { Cpu, HardDrive, PlayCircle, Thermometer, Zap } from 'lucide-react'
import { useState } from 'react'
import { useTranslation } from 'react-i18next'
import { Link } from 'react-router-dom'
import { VramTimeSeries } from '@/components/charts/SimpleCharts'
import { MemoryLedgerPanel } from '@/components/domain/MemoryLedgerPanel'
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
  Select,
  Stat,
  toast,
} from '@/components/ui'
import { DataTable, KeyValue } from '@/components/ui/table'
import {
  queryKeys,
  useCancelJob,
  useInfrastructure,
  useOrphans,
  useResumeJob,
  useTelemetry,
} from '@/hooks/queries'
import { useQueryClient } from '@tanstack/react-query'
import { ApiError } from '@/lib/api'
import {
  formatBytes,
  formatDateTime,
  formatNumber,
  formatPercentPoints,
  formatRelative,
  formatVram,
} from '@/lib/format'
import { gpuDeviceLabel } from '@/lib/gpuDevices'
import { isTelemetryStale } from '@/lib/telemetry'
import { cn } from '@/lib/utils'
import { useCan } from '@/store/auth'
import type { GpuDevice, InfrastructureOverview, TelemetrySample } from '@/lib/types'

/**
 * The queue is shared: a job's existence and position are visible to everyone, but
 * another project's job name and ID are hidden (`infrastructure._job_label`:
 * `restricted: true`, `id`/`name` null). The type assumes these fields are required;
 * here their real shape is read.
 */
type QueueEntry = Omit<InfrastructureOverview['queue'][number], 'id' | 'name'> & {
  id: string | null
  name: string | null
  restricted?: boolean
}
type ActiveJob = Omit<NonNullable<InfrastructureOverview['active_job']>, 'id' | 'name'> & {
  id: string | null
  name: string | null
  restricted?: boolean
  /** The run's card (with more than one card). */
  device_index?: number | null
}

export default function InfrastructurePage() {
  const { t } = useTranslation()
  // Resuming and closing a disconnected job need `training:run` in the job's project.
  const can = useCan()
  const { data, isLoading, error, refetch } = useInfrastructure()
  // 60 min x 12 samples/min: the default 500 samples covered ~41 minutes.
  const { data: telemetry } = useTelemetry({ minutes: 60, limit: 800 }, { refetchInterval: 15000 })
  const { data: orphans } = useOrphans()
  const resumeJob = useResumeJob()
  const cancelJob = useCancelJob()
  const queryClient = useQueryClient()
  // With more than one card the chart draws one card's series (samples are per card).
  const [chartDevice, setChartDevice] = useState(0)
  // A rejected resume or close of a disconnected job used to go uncaught: the button
  // kept spinning and the user could not see the reason.
  const failToast = (exception: unknown) =>
    toast('danger', exception instanceof ApiError ? exception.message : t('errors.unknown'))

  if (error && !data)
    return <PageError error={error} onRetry={() => void refetch()} className="m-6" />
  if (isLoading || !data) return <LoadingPanel rows={8} className="m-6" />

  const node = data.nodes.find((item) => item.telemetry) ?? data.nodes[0]
  const devices = node?.devices ?? []
  const multiGpu = devices.length > 1
  const current = node?.telemetry
  // The last sample's card: with more than one card the top boxes say which card it is.
  const currentCard = multiGpu ? t('gpuDevices.card', { index: current?.device_index ?? 0 }) : null
  const chartSamples: TelemetrySample[] | undefined = multiGpu
    ? telemetry?.filter((sample) => (sample.device_index ?? 0) === chartDevice)
    : telemetry
  const chartTotal = multiGpu
    ? (devices.find((device) => device.index === chartDevice)?.memory_total_mb ?? null)
    : (current?.vram_total_mb ?? null)
  // An old measurement (the last sample left after the job finished) is shown as "son olcum".
  const stale = current != null && isTelemetryStale(current.ts)
  const staleNote = stale ? (
    <span className="text-xs text-muted" data-testid="telemetry-stale">
      {t('infrastructure.telemetryStale', { ago: formatRelative(current.ts) })}
    </span>
  ) : null
  const queue = data.queue as QueueEntry[]
  const activeJob = data.active_job as ActiveJob | null
  // With multiple slots more than one job runs; an old server gives only `active_job`.
  const activeJobs: ActiveJob[] = data.active_jobs ?? (activeJob ? [activeJob] : [])

  return (
    <>
      <PageHeader
        title={t('infrastructure.title')}
        description={t('infrastructure.subtitle')}
        badge={
          <div className="flex items-center gap-1.5">
            <Badge tone="outline">{data.compute_provider}</Badge>
            <Badge tone="neutral">
              {t('infrastructure.concurrency')}: {data.gpu_concurrency}
            </Badge>
          </div>
        }
      />
      <PageBody className="space-y-4">
        {data.disk.over_threshold && (
          <Alert tone="danger" title={t('infrastructure.diskOverThreshold')}>
            {formatPercentPoints(data.disk.used_percent)} /{' '}
            {formatPercentPoints(data.disk.threshold_percent, 0)}
          </Alert>
        )}

        <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
          <Stat
            // On unified memory (DGX Spark) there is no separate VRAM counter: the value
            // is the memory use of the whole system.
            label={withCard(
              node?.unified_memory
                ? t('infrastructure.unifiedMemoryUsed')
                : t('infrastructure.vram'),
              currentCard,
            )}
            value={current ? formatVram(current.vram_used_mb) : '—'}
            hint={
              current && (
                <div className="space-y-1">
                  <Progress
                    value={current.vram_used_mb}
                    max={current.vram_total_mb}
                    tone={current.vram_used_mb / current.vram_total_mb > 0.9 ? 'danger' : 'signal'}
                  />
                  {staleNote}
                </div>
              )
            }
            tone="signal"
          />
          <Stat
            label={withCard(t('infrastructure.utilization'), currentCard)}
            value={
              current?.utilization_percent == null
                ? '—'
                : formatPercentPoints(current.utilization_percent, 0)
            }
            hint={
              <span className="flex flex-col gap-0.5">
                <span className="flex items-center gap-1">
                  <Zap className="h-3 w-3" />
                  {/* 0 W is a valid measurement; "—" only when there is no measurement. */}
                  {current?.power_watts == null
                    ? t('infrastructure.powerNotReported')
                    : `${current.power_watts.toFixed(0)} W`}
                </span>
                {/* Utilisation and power are from the same (possibly old) sample too. */}
                {staleNote}
              </span>
            }
          />
          <Stat
            label={withCard(t('infrastructure.temperature'), currentCard)}
            value={current?.temperature_c == null ? '—' : `${current.temperature_c.toFixed(0)} °C`}
            tone={
              stale
                ? 'default'
                : current?.throttling
                  ? 'danger'
                  : (current?.temperature_c ?? 0) > 80
                    ? 'warn'
                    : 'default'
            }
            hint={
              stale ? (
                staleNote
              ) : current?.throttling ? (
                <span className="flex items-center gap-1 text-danger">
                  <Thermometer className="h-3 w-3" />
                  {t('infrastructure.throttlingActive')}
                </span>
              ) : undefined
            }
          />
          <Stat
            label={t('infrastructure.disk')}
            value={formatPercentPoints(data.disk.used_percent, 1)}
            hint={
              <span className="flex items-center gap-1">
                <HardDrive className="h-3 w-3" />
                {formatBytes(data.disk.free_bytes)} {t('infrastructure.diskFree').toLowerCase()}
              </span>
            }
            tone={data.disk.over_threshold ? 'danger' : 'default'}
          />
        </div>

        <div className="grid gap-4 lg:grid-cols-3">
          <Panel className="lg:col-span-2">
            <PanelHeader
              title={
                node?.unified_memory
                  ? t('infrastructure.memoryTimeSeries')
                  : t('training.vramTimeSeries')
              }
              actions={
                multiGpu ? (
                  <span data-testid="chart-device-select">
                    <Select
                      aria-label={t('gpuDevices.label')}
                      value={String(chartDevice)}
                      onChange={(event) => setChartDevice(Number(event.target.value))}
                      className="w-auto"
                    >
                      {devices.map((device) => (
                        <option key={device.index} value={String(device.index)}>
                          {t('gpuDevices.card', { index: device.index })}
                        </option>
                      ))}
                    </Select>
                  </span>
                ) : undefined
              }
            />
            <PanelBody>
              {chartSamples && chartSamples.length > 1 ? (
                <VramTimeSeries
                  data={chartSamples}
                  capacityMb={chartTotal}
                  // The warning line is the share that can be allocated to the model (discrete 94%,
                  // unified 75%), not 85% of the raw total.
                  usableMb={chartTotal ? chartTotal * (node?.unified_memory ? 0.75 : 0.94) : null}
                  height={240}
                />
              ) : (
                <EmptyState title={t('app.empty')} />
              )}
            </PanelBody>
          </Panel>

          <Panel>
            <PanelHeader title={t('infrastructure.disk')} />
            <PanelBody className="space-y-3">
              <Progress
                value={data.disk.used_percent}
                showLabel
                tone={data.disk.over_threshold ? 'danger' : 'data'}
              />
              <KeyValue
                columns={1}
                items={[
                  {
                    label: t('infrastructure.diskTotal'),
                    value: formatBytes(data.disk.total_bytes),
                  },
                  { label: t('infrastructure.diskUsed'), value: formatBytes(data.disk.used_bytes) },
                  {
                    label: t('infrastructure.checkpointSpace'),
                    value: formatBytes(data.disk.checkpoint_bytes),
                  },
                  {
                    label: t('infrastructure.artifactSpace'),
                    value: formatBytes(data.disk.artifact_bytes),
                  },
                  {
                    label: t('infrastructure.diskThreshold'),
                    // A hand-written `%85` showed the percent sign first in the English UI too.
                    value: formatPercentPoints(data.disk.threshold_percent, 0),
                  },
                ]}
              />
              {/* The checkpoint space comes from the DATABASE ledger, the disk usage
                  from the file system. After a deletion the two disagree for a
                  while: the object store returns the space with a delay. Not
                  saying this left the question "I deleted it but the disk
                  did not free up" unanswered. */}
              {(data.disk.recently_deleted_bytes ?? 0) > 0 && (
                <Alert tone="info" title={t('infrastructure.releasePendingTitle')}>
                  {t('infrastructure.releasePending', {
                    size: formatBytes(data.disk.recently_deleted_bytes ?? 0),
                    minutes: data.disk.release_window_minutes ?? 15,
                  })}
                </Alert>
              )}
              <p className="mt-3 text-xs text-muted">{t('infrastructure.reclaimDelayHint')}</p>
            </PanelBody>
          </Panel>
        </div>

        <Panel>
          <PanelHeader title={t('infrastructure.nodes')} />
          <DataTable
            columns={[
              {
                key: 'host',
                header: t('infrastructure.nodes'),
                cell: (row) => <Code>{row.hostname}</Code>,
              },
              {
                key: 'gpu',
                header: t('infrastructure.gpuModel'),
                cell: (row) => row.gpu_model ?? '—',
              },
              {
                key: 'vram',
                header: data.nodes.some((item) => item.unified_memory)
                  ? t('infrastructure.memory')
                  : t('infrastructure.vram'),
                align: 'right',
                cell: (row) => formatVram(row.vram_total_mb),
              },
              {
                key: 'cpu',
                header: t('infrastructure.cpu'),
                align: 'right',
                cell: (row) => (
                  <span className="flex items-center justify-end gap-1">
                    <Cpu className="h-3 w-3" />
                    {formatNumber(row.cpu_cores)}
                  </span>
                ),
              },
              {
                key: 'driver',
                header: t('infrastructure.driver'),
                cell: (row) => <Code>{row.driver_version ?? '—'}</Code>,
              },
              {
                key: 'cuda',
                header: t('infrastructure.cuda'),
                cell: (row) => <Code>{row.cuda_version ?? '—'}</Code>,
              },
              {
                key: 'status',
                header: t('infrastructure.status'),
                cell: (row) => (
                  <Badge
                    tone={row.heartbeat_stale ? 'danger' : row.status === 'busy' ? 'signal' : 'ok'}
                  >
                    {row.heartbeat_stale
                      ? t('infrastructure.heartbeatStale')
                      : t(`infrastructure.nodeStatuses.${row.status}` as never)}
                  </Badge>
                ),
              },
              {
                key: 'heartbeat',
                header: t('infrastructure.heartbeat'),
                align: 'right',
                cell: (row) => (
                  <span className="text-2xs">{formatRelative(row.last_heartbeat_at)}</span>
                ),
              },
            ]}
            rows={data.nodes}
            rowKey={(row) => row.id}
            empty={<EmptyState title={t('app.empty')} />}
          />
        </Panel>

        {multiGpu && <GpuDevicesPanel devices={devices} measuredAt={node?.last_heartbeat_at} />}

        {data.memory_ledger && <MemoryLedgerPanel ledger={data.memory_ledger} />}

        <div className="grid gap-4 lg:grid-cols-2">
          <Panel>
            <PanelHeader
              title={t('infrastructure.queue')}
              description={`${t('infrastructure.queueLength')}: ${queue.length}`}
            />
            <PanelBody className="space-y-2">
              {activeJobs.length > 1 && (
                <p className="label-caps">
                  {t('infrastructure.activeJobs', { count: activeJobs.length })}
                </p>
              )}
              {activeJobs.map((job, index) => (
                <ActiveJobCard
                  key={job.id ?? `restricted-${index}`}
                  job={job}
                  showDevice={multiGpu}
                />
              ))}
              {queue.length === 0 ? (
                <p className="text-xs text-ink-faint">{t('infrastructure.noQueue')}</p>
              ) : (
                queue.map((item) => {
                  const restricted = Boolean(item.restricted || !item.id)
                  const rowClass =
                    'flex items-center justify-between gap-2 rounded-panel border border-line bg-surface-sunken px-3 py-2'
                  const content = (
                    <>
                      <span className="flex min-w-0 items-center gap-2">
                        <Badge tone="neutral">#{item.position}</Badge>
                        {item.kind === 'export' && (
                          <Badge tone="outline">{t('exports.title')}</Badge>
                        )}
                        <span
                          className={cn(
                            'truncate text-xs',
                            restricted ? 'text-ink-muted' : 'text-ink',
                          )}
                        >
                          {restricted
                            ? t('infrastructure.restrictedJob')
                            : item.kind === 'export'
                              ? t(`exports.targets.${item.name}` as never, {
                                  defaultValue: item.name ?? '',
                                })
                              : item.name}
                        </span>
                      </span>
                      <span className="font-mono text-2xs text-ink-faint">
                        {formatVram(item.estimated_vram_mb)}
                      </span>
                    </>
                  )
                  return restricted ? (
                    <div
                      key={`restricted-${item.position}`}
                      className={rowClass}
                      title={t('infrastructure.restrictedJobHint')}
                      data-testid="queue-restricted"
                    >
                      {content}
                    </div>
                  ) : (
                    <Link
                      key={item.id}
                      // Exports open on their own page, NOT in the training
                      // details; sending them to the same path gave "bulunamadi".
                      to={item.kind === 'export' ? '/app/exports' : `/app/runs/${item.id}`}
                      className={rowClass}
                    >
                      {content}
                    </Link>
                  )
                })
              )}
              {queue.some((item) => item.restricted || !item.id) && (
                <p className="text-2xs text-ink-faint">{t('infrastructure.restrictedJobHint')}</p>
              )}
            </PanelBody>
          </Panel>

          <Panel>
            <PanelHeader title={t('infrastructure.orphans')} />
            <PanelBody className="space-y-2">
              {!orphans || orphans.length === 0 ? (
                <p className="text-xs text-ink-faint">{t('infrastructure.noOrphans')}</p>
              ) : (
                orphans.map((orphan) => (
                  <div
                    key={orphan.job_id}
                    className="rounded-panel border border-warn/30 bg-warn/5 px-3 py-2"
                  >
                    <div className="flex items-center justify-between gap-2">
                      <Link
                        to={`/app/runs/${orphan.job_id}`}
                        className="truncate text-xs text-ink hover:text-signal"
                      >
                        {orphan.name}
                      </Link>
                      {can('training:run', orphan.project_id) && (
                        <span className="flex shrink-0 items-center gap-1.5">
                          {orphan.can_resume && (
                            <Button
                              size="sm"
                              variant="secondary"
                              loading={resumeJob.isPending}
                              onClick={async () => {
                                try {
                                  await resumeJob.mutateAsync({ jobId: orphan.job_id })
                                  toast('ok', t('training.resumed'))
                                } catch (exception) {
                                  failToast(exception)
                                }
                              }}
                            >
                              <PlayCircle className="h-3.5 w-3.5" />
                              {t('infrastructure.orphanResume')}
                            </Button>
                          )}
                          {/* Closing a disconnected job: there used to be no way to
                              drop it from the list. */}
                          <Button
                            size="sm"
                            variant="ghost"
                            loading={cancelJob.isPending}
                            onClick={async () => {
                              try {
                                await cancelJob.mutateAsync({
                                  jobId: orphan.job_id,
                                  reason: 'baglantisi kopan is kapatildi',
                                })
                                await queryClient.invalidateQueries({
                                  queryKey: queryKeys.orphans(),
                                })
                                toast('ok', t('infrastructure.orphanCancelled'))
                              } catch (exception) {
                                failToast(exception)
                              }
                            }}
                          >
                            {t('infrastructure.orphanCancel')}
                          </Button>
                        </span>
                      )}
                    </div>
                    <p className="mt-1 text-2xs text-ink-muted">
                      {t('infrastructure.heartbeat')}: {formatDateTime(orphan.last_heartbeat_at)}
                    </p>
                  </div>
                ))
              )}
            </PanelBody>
          </Panel>
        </div>
      </PageBody>
    </>
  )
}

function ActiveJobCard({ job, showDevice = false }: { job: ActiveJob; showDevice?: boolean }) {
  const { t } = useTranslation()
  if (job.restricted || !job.id) {
    // Another project's job: name and ID hidden, no link (opening it would give
    // 403/404). Its existence and stage are still visible.
    return (
      <div
        className="rounded-panel border border-line bg-surface-sunken px-3 py-2"
        data-testid="active-job-restricted"
      >
        <p className="label-caps">{t('infrastructure.activeJob')}</p>
        <p className="mt-0.5 text-sm text-ink-muted">{t('infrastructure.restrictedJob')}</p>
        <p className="text-2xs text-ink-faint">{t(`training.stages.${job.stage}` as never)}</p>
      </div>
    )
  }
  return (
    <Link
      to={`/app/runs/${job.id}`}
      className="block rounded-panel border border-signal/30 bg-signal/5 px-3 py-2"
    >
      <p className="label-caps">{t('infrastructure.activeJob')}</p>
      <p className="mt-0.5 truncate text-sm text-ink">{job.name}</p>
      <p className="text-2xs text-ink-faint">
        {t(`training.stages.${job.stage}` as never)}
        {showDevice && job.device_index != null && (
          <> · {t('gpuDevices.card', { index: job.device_index })}</>
        )}
      </p>
    </Link>
  )
}

function withCard(label: string, card: string | null): string {
  return card ? `${label} · ${card}` : label
}

/**
 * On a machine with more than one GPU, the last measurement of each card (pulse, 15 s).
 * A job runs on a single card; the memory ledger reserves a separate budget per card.
 */
function GpuDevicesPanel({
  devices,
  measuredAt,
}: {
  devices: GpuDevice[]
  measuredAt: string | null | undefined
}) {
  const { t } = useTranslation()
  return (
    <Panel data-testid="gpu-devices">
      <PanelHeader
        title={t('infrastructure.devices.title')}
        description={t('infrastructure.devices.description', {
          ago: formatRelative(measuredAt ?? null),
        })}
      />
      <DataTable
        columns={[
          {
            key: 'card',
            header: t('infrastructure.devices.card'),
            cell: (row) => (
              <span className="flex flex-col">
                <span className="text-sm text-ink">
                  {gpuDeviceLabel({ ...row, memory_total_mb: null }, t)}
                </span>
                {row.uuid && <Code className="text-2xs">{row.uuid}</Code>}
              </span>
            ),
          },
          {
            key: 'memory',
            header: t('infrastructure.vram'),
            align: 'right',
            cell: (row) =>
              row.memory_total_mb == null ? (
                '—'
              ) : (
                <span className="flex min-w-32 flex-col items-end gap-1">
                  <span className="font-mono text-xs">
                    {row.memory_used_mb == null
                      ? formatVram(row.memory_total_mb)
                      : `${formatVram(row.memory_used_mb)} / ${formatVram(row.memory_total_mb)}`}
                  </span>
                  {row.memory_used_mb != null && (
                    <Progress value={row.memory_used_mb} max={row.memory_total_mb} />
                  )}
                </span>
              ),
          },
          {
            key: 'utilization',
            header: t('infrastructure.utilization'),
            align: 'right',
            cell: (row) =>
              row.utilization_percent == null
                ? '—'
                : formatPercentPoints(row.utilization_percent, 0),
          },
          {
            key: 'temperature',
            header: t('infrastructure.temperature'),
            align: 'right',
            cell: (row) => (row.temperature_c == null ? '—' : `${row.temperature_c.toFixed(0)} °C`),
          },
          {
            key: 'power',
            header: t('infrastructure.power'),
            align: 'right',
            cell: (row) =>
              row.power_watts == null
                ? t('infrastructure.powerNotReported')
                : `${row.power_watts.toFixed(0)} W`,
          },
          {
            key: 'cc',
            header: t('infrastructure.devices.computeCapability'),
            align: 'right',
            cell: (row) => <Code>{row.compute_capability ?? '—'}</Code>,
          },
        ]}
        rows={devices}
        rowKey={(row) => String(row.index)}
      />
    </Panel>
  )
}
