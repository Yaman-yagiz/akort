import {
  Activity,
  AlertTriangle,
  CheckCircle2,
  HardDrive,
  Plus,
  ShieldCheck,
  Timer,
  Unplug,
  XCircle,
  MemoryStick,
} from 'lucide-react'
import { useMemo, type ReactNode } from 'react'
import { useTranslation } from 'react-i18next'
import { Link } from 'react-router-dom'
import { PageBody, PageHeader } from '@/components/layout/AppShell'
import { PageError } from '@/components/domain/PageError'
import { PrimaryMetricValue } from '@/components/domain/PrimaryMetricValue'
import { RoadmapCard } from '@/components/domain/RoadmapCard'
import { JobStatusBadge, MockBadge } from '@/components/domain/StatusBadge'
import {
  Badge,
  Button,
  EmptyState,
  LoadingPanel,
  Panel,
  PanelBody,
  PanelHeader,
  Progress,
} from '@/components/ui'
import { Column, DataTable } from '@/components/ui/table'
import { useDashboardLive } from '@/hooks/insights'
import { useProjects } from '@/hooks/queries'
import {
  formatBytes,
  formatDecimal,
  formatDuration,
  formatNumber,
  formatPercentPoints,
  formatRelative,
  formatVram,
} from '@/lib/format'
import { computeRoadmap } from '@/lib/roadmap'
import { cn } from '@/lib/utils'
import { useAuthStore } from '@/store/auth'
import { useUiStore } from '@/store/ui'
import type { DashboardBestResult, DashboardData } from '@/lib/types'

/** The disk enters the "attention" list when it is this many points from the threshold. */
const DISK_WARN_POINTS = 5

type RecentRun = DashboardData['recent_runs'][number]

function AttentionItem({
  tone,
  icon: Icon,
  title,
  children,
  action,
}: {
  tone: 'danger' | 'warn' | 'info'
  icon: typeof AlertTriangle
  title: ReactNode
  children?: ReactNode
  action?: ReactNode
}) {
  const color = { danger: 'text-danger', warn: 'text-warn', info: 'text-info' }[tone]
  return (
    <li className="flex items-start gap-3 px-4 py-3">
      <Icon className={cn('mt-0.5 h-4 w-4 shrink-0', color)} aria-hidden />
      <div className="min-w-0 flex-1 space-y-1">
        <p className="text-xs font-medium text-ink">{title}</p>
        {children}
      </div>
      {action && <div className="shrink-0">{action}</div>}
    </li>
  )
}

function AttentionPanel({ data }: { data: DashboardData }) {
  const { t, i18n } = useTranslation()
  const attention = data.attention
  const disk = data.disk
  const pointsLeft = disk.threshold_percent - disk.used_percent
  const diskNear = !disk.over_threshold && pointsLeft <= DISK_WARN_POINTS
  const failed = attention?.failed_runs ?? []
  const items: ReactNode[] = []

  if (disk.over_threshold || diskNear) {
    items.push(
      <AttentionItem
        key="disk"
        tone={disk.over_threshold ? 'danger' : 'warn'}
        icon={HardDrive}
        title={
          disk.over_threshold
            ? t('insights.dashboard.diskOver')
            : t('insights.dashboard.diskNear', { points: formatDecimal(pointsLeft, 1) })
        }
      >
        <p className="text-2xs text-ink-muted">
          {t('insights.dashboard.diskDetail', {
            used: formatPercentPoints(disk.used_percent, 1),
            threshold: formatPercentPoints(disk.threshold_percent, 0),
            checkpoints: formatBytes(disk.checkpoint_bytes),
          })}
        </p>
        {(attention?.checkpoint_heavy_runs.length ?? 0) > 0 && (
          <>
            <p className="text-2xs text-ink-faint">{t('insights.dashboard.checkpointHint')}</p>
            <ul className="space-y-0.5">
              {attention!.checkpoint_heavy_runs.map((run) => (
                <li key={run.job_id} className="flex items-baseline justify-between gap-2">
                  <Link
                    to={`/app/runs/${run.job_id}`}
                    className="truncate text-2xs text-ink hover:text-signal"
                  >
                    {run.name}
                  </Link>
                  <span className="shrink-0 font-mono text-2xs text-ink-faint">
                    {t('insights.dashboard.checkpointRow', {
                      size: formatBytes(run.checkpoint_bytes),
                      count: run.checkpoints,
                    })}
                  </span>
                </li>
              ))}
            </ul>
          </>
        )}
      </AttentionItem>,
    )
  }

  if (attention && attention.failed_runs_total > 0) {
    items.push(
      <AttentionItem
        key="failed"
        tone="danger"
        icon={XCircle}
        title={t('insights.dashboard.failedRuns', {
          count: attention.failed_runs_total,
          days: attention.window_days,
        })}
        action={
          <Link to="/app/runs?status=failed">
            <Button size="sm" variant="ghost">
              {t('insights.dashboard.showFailed')}
            </Button>
          </Link>
        }
      >
        <ul className="space-y-1">
          {failed.slice(0, 3).map((run) => (
            <li key={run.job_id} className="min-w-0">
              <Link
                to={`/app/runs/${run.job_id}`}
                className="block truncate text-2xs font-medium text-ink hover:text-signal"
              >
                {run.name}
              </Link>
              {/* An ERROR, not a stage: writing "Model yukleniyor" on a failed
                  run did not say what broke. */}
              <p className="truncate text-2xs text-danger" title={run.error_message ?? undefined}>
                {run.error_code && i18n.exists(`training.errorCodes.${run.error_code}`)
                  ? t(`training.errorCodes.${run.error_code}` as never)
                  : (run.error_message ?? run.error_code ?? t('insights.dashboard.unknownError'))}
              </p>
            </li>
          ))}
        </ul>
      </AttentionItem>,
    )
  }

  if (attention && attention.pending_approvals > 0) {
    items.push(
      <AttentionItem
        key="approvals"
        tone="warn"
        icon={ShieldCheck}
        title={t('insights.dashboard.pendingApprovals', { count: attention.pending_approvals })}
        action={
          <Link to="/app/approvals">
            <Button size="sm" variant="ghost">
              {t('insights.dashboard.openApprovals')}
            </Button>
          </Link>
        }
      />,
    )
  }

  if (attention && attention.orphaned_jobs > 0) {
    items.push(
      <AttentionItem
        key="orphaned"
        tone="warn"
        icon={Unplug}
        title={t('insights.dashboard.orphaned', { count: attention.orphaned_jobs })}
        action={
          <Link to="/app/infrastructure">
            <Button size="sm" variant="ghost">
              {t('insights.dashboard.openInfrastructure')}
            </Button>
          </Link>
        }
      />,
    )
  }

  return (
    <Panel className="order-first lg:order-0 lg:col-span-2">
      <PanelHeader
        title={t('insights.dashboard.attention')}
        actions={items.length > 0 && <Badge tone="warn">{items.length}</Badge>}
      />
      {items.length === 0 ? (
        <p className="flex items-center gap-2 px-4 py-4 text-xs text-ink-muted">
          <CheckCircle2 className="h-4 w-4 text-ok" aria-hidden />
          {t('insights.dashboard.allClear')}
        </p>
      ) : (
        <ul className="divide-y divide-line/60">{items}</ul>
      )}
    </Panel>
  )
}

function RunningPanel({ data, action }: { data: DashboardData; action?: ReactNode }) {
  const { t } = useTranslation()
  return (
    <Panel className="lg:col-span-3">
      <PanelHeader
        title={t('insights.dashboard.running')}
        description={t('insights.dashboard.queue', { count: data.queue_length })}
        actions={
          <Link to="/app/runs">
            <Button size="sm" variant="ghost">
              {t('app.showMore')}
            </Button>
          </Link>
        }
      />
      <PanelBody className="space-y-3">
        {data.active_runs.length === 0 ? (
          <EmptyState
            icon={Activity}
            title={t('insights.dashboard.runningEmpty')}
            className="py-8"
            action={action}
          />
        ) : (
          data.active_runs.map((run) => (
            <Link
              key={run.job_id}
              to={`/app/runs/${run.job_id}`}
              className="block rounded-panel border border-line bg-surface-sunken p-3 transition-colors hover:border-line-strong"
            >
              <div className="flex flex-wrap items-center gap-2">
                <span className="truncate text-sm font-medium text-ink">{run.name}</span>
                <JobStatusBadge status={run.status} />
                {run.is_mock && <MockBadge />}
                <Badge tone="outline">{t(`training.stages.${run.stage}` as never)}</Badge>
              </div>
              <div className="mt-2.5">
                <Progress
                  value={run.current_step}
                  max={run.total_steps ?? 100}
                  showLabel
                  tone="signal"
                />
              </div>
              <div className="mt-2 flex flex-wrap gap-4 font-mono text-2xs text-ink-faint">
                <span>
                  {t('training.step')} {formatNumber(run.current_step)}
                  {run.total_steps ? ` / ${formatNumber(run.total_steps)}` : ''}
                </span>
                {run.eta_seconds !== null && (
                  <span className="flex items-center gap-1">
                    <Timer className="h-3 w-3" aria-hidden />
                    {formatDuration(run.eta_seconds)}
                  </span>
                )}
                {/* `&&` printed "0" at 0; memory icon (a lightning bolt means power). */}
                {run.peak_vram_mb != null && run.peak_vram_mb > 0 && (
                  <span className="flex items-center gap-1" title={t('training.peakMemory')}>
                    <MemoryStick className="h-3 w-3" aria-hidden />
                    {formatVram(run.peak_vram_mb)}
                  </span>
                )}
              </div>
            </Link>
          ))
        )}
      </PanelBody>
    </Panel>
  )
}

function BestResultsPanel({ data }: { data: DashboardData }) {
  const { t } = useTranslation()
  // The old format ({key: {value, run_id}}) produced meaningless "bests"
  // (learning_rate, epoch); only the primary metric per template is shown.
  const rows = Object.entries(data.best_metrics).filter(
    (entry): entry is [string, DashboardBestResult] =>
      typeof entry[1]?.key === 'string' && typeof entry[1]?.job_id === 'string',
  )
  return (
    <Panel className="lg:col-span-2">
      <PanelHeader
        title={t('insights.dashboard.bestResults')}
        description={t('insights.dashboard.bestResultsHint')}
      />
      {rows.length === 0 ? (
        <p className="px-4 py-4 text-xs text-ink-faint">{t('insights.dashboard.bestEmpty')}</p>
      ) : (
        <ul className="divide-y divide-line/60">
          {rows.map(([template, best]) => (
            <li
              key={template}
              className="flex flex-wrap items-center justify-between gap-x-4 gap-y-1 px-4 py-2.5"
            >
              <div className="min-w-0">
                <p className="truncate font-mono text-2xs text-ink-muted">{template}</p>
                <Link
                  to={`/app/runs/${best.job_id}`}
                  className="block truncate text-xs text-ink hover:text-signal"
                >
                  {best.name}
                </Link>
              </div>
              <PrimaryMetricValue metric={best} />
            </li>
          ))}
        </ul>
      )}
    </Panel>
  )
}

function MachinePanel({ data }: { data: DashboardData }) {
  const { t } = useTranslation()
  return (
    <Panel>
      <PanelHeader title={t('insights.dashboard.machine')} />
      <PanelBody className="space-y-3">
        <div className="space-y-1">
          <div className="flex justify-between text-2xs">
            <span className="text-ink-faint">{t('dashboard.diskUsage')}</span>
            <span className="font-mono text-ink-muted">
              {formatPercentPoints(data.disk.used_percent, 1)} /{' '}
              {formatPercentPoints(data.disk.threshold_percent, 0)}
            </span>
          </div>
          <Progress
            value={data.disk.used_percent}
            tone={
              data.disk.over_threshold
                ? 'danger'
                : data.disk.threshold_percent - data.disk.used_percent <= DISK_WARN_POINTS
                  ? 'warn'
                  : 'data'
            }
          />
        </div>
        <dl className="space-y-1.5 text-2xs">
          <div className="flex justify-between gap-3">
            <dt className="text-ink-faint">{t('infrastructure.diskUsed')}</dt>
            <dd className="font-mono text-ink-muted">
              {formatBytes(data.disk.used_bytes)} / {formatBytes(data.disk.total_bytes)}
            </dd>
          </div>
          <div className="flex justify-between gap-3">
            <dt className="text-ink-faint">{t('dashboard.checkpointSpace')}</dt>
            <dd className="font-mono text-ink-muted">{formatBytes(data.disk.checkpoint_bytes)}</dd>
          </div>
          <div className="flex justify-between gap-3">
            <dt className="text-ink-faint">{t('infrastructure.gpuModel')}</dt>
            {/* If there is a machine in use, IT is shown; the name in .env is only
                a planning budget. */}
            <dd className="truncate font-mono text-ink-muted">
              {data.gpu.detected_name ?? data.gpu.name}
            </dd>
          </div>
          {/* The capacity the preflight actually used, and its source. Previously
              the configured value (8188) was shown; on a 36 GB machine it
              said "8 GiB". */}
          {data.gpu.capacity_mb ? (
            <div className="flex justify-between gap-3">
              <dt className="text-ink-faint">{t('dashboard.plannedBudget')}</dt>
              <dd
                className="truncate font-mono text-ink-faint"
                title={t(`dashboard.capacitySource.${capacitySourceKey(data.gpu.capacity_source)}`)}
              >
                {formatVram(data.gpu.capacity_mb)} ·{' '}
                {t(`dashboard.capacitySource.${capacitySourceKey(data.gpu.capacity_source)}`)}
              </dd>
            </div>
          ) : null}
        </dl>
      </PanelBody>
    </Panel>
  )
}

function Inventory({ data }: { data: DashboardData }) {
  const { t } = useTranslation()
  const cells: Array<{ label: string; value: string; to?: string }> = [
    {
      label: t('dashboard.counts.datasets'),
      value: formatNumber(data.counts.datasets),
      to: '/app/datasets',
    },
    { label: t('dashboard.counts.runs'), value: formatNumber(data.counts.runs), to: '/app/runs' },
    {
      label: t('dashboard.counts.models'),
      value: formatNumber(data.counts.models),
      to: '/app/models',
    },
    {
      label: t('insights.dashboard.promoted'),
      value: formatNumber(data.counts.promoted_versions),
      to: '/app/registry',
    },
    {
      label: t('dashboard.counts.exports'),
      value: formatNumber(data.counts.exports),
      to: '/app/exports',
    },
    {
      label: t('insights.dashboard.gpuHours'),
      value: formatDecimal(data.total_gpu_hours, 2),
    },
  ]
  // Counters are secondary: small and on one line; two columns on mobile (full
  // cards filled the first screen with numbers alone).
  return (
    <section aria-label={t('insights.dashboard.inventory')}>
      <p className="label-caps mb-1.5">{t('insights.dashboard.inventory')}</p>
      <dl className="grid grid-cols-2 gap-2 sm:grid-cols-3 lg:grid-cols-6">
        {cells.map((cell) => {
          const body = (
            <>
              <dt className="truncate text-2xs text-ink-faint">{cell.label}</dt>
              <dd className="font-mono text-sm tabular-nums text-ink">{cell.value}</dd>
            </>
          )
          return cell.to ? (
            <Link
              key={cell.label}
              to={cell.to}
              className="rounded-panel border border-line bg-surface px-3 py-2 transition-colors hover:border-line-strong"
            >
              {body}
            </Link>
          ) : (
            <div key={cell.label} className="rounded-panel border border-line bg-surface px-3 py-2">
              {body}
            </div>
          )
        })}
      </dl>
    </section>
  )
}

export default function DashboardPage() {
  const { t } = useTranslation()
  const projectId = useUiStore((state) => state.activeProjectId)
  const roadmapHidden = useUiStore((state) =>
    projectId ? Boolean(state.roadmapHidden[projectId]) : false,
  )
  const setRoadmapHidden = useUiStore((state) => state.setRoadmapHidden)
  const canWrite = useAuthStore((state) => state.canWrite(projectId))
  const canAddData = useAuthStore((state) => state.can('dataset:write', projectId))
  const canTrain = useAuthStore((state) => state.can('training:run', projectId))
  const { data, isLoading, error, refetch } = useDashboardLive(projectId)
  // The SAME query as the project picker: no extra request.
  const { data: projects } = useProjects({ limit: 100 })
  const projectName = projects?.items.find((item) => item.id === projectId)?.name ?? null

  const roadmap = useMemo(
    () =>
      data
        ? computeRoadmap({
            hasProject: Boolean(projectId),
            lifecycle: data.lifecycle,
            datasetCount: data.counts.datasets,
          })
        : null,
    [data, projectId],
  )

  const recentColumns: Column<RecentRun>[] = [
    {
      key: 'name',
      header: t('training.jobName'),
      primary: true,
      cell: (row) => (
        <Link
          to={`/app/runs/${row.job_id}`}
          className="flex items-center gap-2 text-ink hover:text-signal"
        >
          <span className="truncate">{row.name}</span>
          {row.is_mock && <MockBadge />}
        </Link>
      ),
    },
    {
      key: 'status',
      header: t('infrastructure.status'),
      cell: (row) => <JobStatusBadge status={row.status} />,
    },
    {
      key: 'template',
      header: t('training.template'),
      hideOnMobile: true,
      cell: (row) => <span className="font-mono text-2xs">{row.template_key ?? '—'}</span>,
    },
    {
      key: 'primary',
      header: t('insights.metric.primary'),
      align: 'right',
      cell: (row) => <PrimaryMetricValue metric={row.primary_metric} />,
    },
    {
      key: 'duration',
      header: t('training.duration'),
      align: 'right',
      hideOnMobile: true,
      cell: (row) => (
        <span className="whitespace-nowrap">{formatDuration(row.duration_seconds)}</span>
      ),
    },
    {
      key: 'created',
      header: t('audit.timestamp'),
      align: 'right',
      cell: (row) => (
        <span className="whitespace-nowrap text-2xs">{formatRelative(row.created_at)}</span>
      ),
    },
  ]

  // The header action follows the lifecycle: with no data, "Egitim baslat" (start
  // training) took the user to an empty form.
  const next = roadmap && !roadmap.complete ? roadmap.next : null
  const headerAction =
    canAddData && next?.key === 'data' ? (
      <Link to="/app/datasets/new">
        <Button variant="primary" size="sm">
          <Plus className="h-3.5 w-3.5" />
          {t('datasets.create')}
        </Button>
      </Link>
    ) : canTrain && projectId ? (
      <Link to="/app/runs/new">
        <Button variant="primary" size="sm">
          <Plus className="h-3.5 w-3.5" />
          {t('dashboard.startTraining')}
        </Button>
      </Link>
    ) : null

  const runningAction =
    canTrain && (data?.lifecycle?.ready_datasets ?? 0) > 0 && (roadmapHidden || !next) ? (
      <Link to="/app/runs/new">
        <Button size="sm" variant="secondary">
          {t('dashboard.startTraining')}
        </Button>
      </Link>
    ) : undefined

  return (
    <>
      <PageHeader
        title={t('dashboard.title')}
        description={t('insights.dashboard.subtitle')}
        actions={headerAction}
      />
      <PageBody className="space-y-5">
        {isLoading && <LoadingPanel rows={6} />}
        {error && !data && <PageError error={error} onRetry={() => void refetch()} />}

        {data && (
          <>
            {roadmap && !roadmapHidden && (
              <RoadmapCard
                roadmap={roadmap}
                projectName={projectName}
                canAct={canWrite}
                onHide={projectId ? () => setRoadmapHidden(projectId, true) : undefined}
              />
            )}
            {roadmap && roadmapHidden && !roadmap.complete && projectId && (
              <div className="flex justify-end">
                <Button
                  size="sm"
                  variant="ghost"
                  onClick={() => setRoadmapHidden(projectId, false)}
                >
                  {t('insights.roadmap.show')}
                </Button>
              </div>
            )}

            <div className="grid gap-4 lg:grid-cols-5">
              <RunningPanel data={data} action={runningAction} />
              <AttentionPanel data={data} />
            </div>

            <Panel>
              <PanelHeader
                title={t('insights.dashboard.recentRuns')}
                actions={
                  <Link to="/app/runs">
                    <Button size="sm" variant="ghost">
                      {t('app.showMore')}
                    </Button>
                  </Link>
                }
              />
              <DataTable
                columns={recentColumns}
                rows={data.recent_runs}
                rowKey={(row) => row.run_id}
                empty={
                  <EmptyState
                    title={t('training.emptyTitle')}
                    description={t('training.emptyBody')}
                    className="py-8"
                  />
                }
              />
            </Panel>

            <div className="grid gap-4 lg:grid-cols-3">
              <BestResultsPanel data={data} />
              <MachinePanel data={data} />
            </div>

            <Inventory data={data} />
          </>
        )}
      </PageBody>
    </>
  )
}

/** Server capacity source -> translation key (profile sources share one key). */
function capacitySourceKey(source: string | undefined): 'node' | 'nodeUnified' | 'profile' {
  if (source === 'node') return 'node'
  if (source === 'node_unified_memory') return 'nodeUnified'
  return 'profile'
}
