import { ArrowUpRight, Plus, Sparkles, Square, Trash2 } from 'lucide-react'
import { useEffect, useState } from 'react'
import { useTranslation } from 'react-i18next'
import { Link, useNavigate, useSearchParams } from 'react-router-dom'
import { ParallelCoordinates } from '@/components/charts/ParallelCoordinates'
import { ConfirmActionDialog, ConfirmDeleteDialog } from '@/components/domain/ConfirmDialog'
import { JobStatusBadge } from '@/components/domain/StatusBadge'
import { PageError } from '@/components/domain/PageError'
import { PageBody, PageHeader } from '@/components/layout/AppShell'
import {
  Alert,
  Badge,
  Button,
  Code,
  EmptyState,
  Field,
  LoadingPanel,
  Panel,
  PanelBody,
  PanelHeader,
  Select,
  Stat,
  toast,
} from '@/components/ui'
import { Column, DataTable, KeyValue } from '@/components/ui/table'
import {
  useCancelSweep,
  useDeleteSweep,
  useSweep,
  useSweeps,
  useUpdateSweep,
} from '@/hooks/queries'
import { ApiError, localizeApiError } from '@/lib/api'
import { formatDateTime, formatDecimal, formatDuration, formatNumber } from '@/lib/format'
import { issueText } from '@/lib/serverText'
import { useAuthStore } from '@/store/auth'
import { useUiStore } from '@/store/ui'
import type { Sweep, SweepDetail, SweepTrial } from '@/lib/types'

/**
 * A config value in a table cell.
 *
 * `String(value)` would produce `[object Object]` for a nested object; the user
 * could not see which value was tried.
 */
function formatConfigValue(value: unknown): string {
  if (value === null || value === undefined) return '—'
  if (typeof value === 'object') return JSON.stringify(value)
  return String(value)
}

export default function SweepsPage() {
  const { t } = useTranslation()
  const navigate = useNavigate()
  const projectId = useUiStore((state) => state.activeProjectId)
  const canTrain = useAuthStore((state) => state.can('training:run', projectId))

  const {
    data: sweeps,
    isLoading,
    isFetching: sweepsFetching,
    refetch: refetchSweeps,
  } = useSweeps(projectId)
  // The selected sweep lives in the address: the new sweep page opens the sweep it
  // created with `?sweep=`, and the selection survives a page reload.
  const [searchParams, setSearchParams] = useSearchParams()
  const selected = searchParams.get('sweep')
  const setSelected = (id: string) =>
    setSearchParams(
      (previous) => {
        const next = new URLSearchParams(previous)
        next.set('sweep', id)
        return next
      },
      { replace: true },
    )
  // A deleted sweep leaves the selection; the first sweep opens when the list arrives.
  const clearSelection = () =>
    setSearchParams(
      (previous) => {
        const next = new URLSearchParams(previous)
        next.delete('sweep')
        return next
      },
      { replace: true },
    )
  // The details of a deleted sweep are not requested again. Removing the selection
  // from the address runs as a transition in React Router; the cache cleanup
  // triggered a render before it and the deleted record was requested again (now
  // and then in the full suite). Local state is applied in the same render as the notification.
  const [deletedId, setDeletedId] = useState<string | null>(null)
  const {
    data: detail,
    error: detailError,
    refetch: refetchDetail,
  } = useSweep(selected && selected !== deletedId ? selected : undefined)

  // Details refresh live; the list row must not stay at "Suruyor".
  const listedStatus = sweeps?.find((sweep) => sweep.id === detail?.id)?.status
  useEffect(() => {
    if (detail && listedStatus && listedStatus !== detail.status) void refetchSweeps()
  }, [detail, listedStatus, refetchSweeps])

  // Open the first sweep when the list arrives: showing an empty detail panel
  // does not tell the user there is something to click. If the selected sweep is
  // not in this project's list (deleted, project changed), switch to the first sweep.
  // No decision while the list is refreshing: a newly created sweep is not yet
  // in the old cached list.
  useEffect(() => {
    if (!sweeps || sweepsFetching) return
    if (selected && sweeps.some((sweep) => sweep.id === selected)) return
    if (sweeps.length) setSelected(sweeps[0].id)
    else if (selected) clearSelection()
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [sweeps, selected, sweepsFetching])

  const columns: Column<Sweep>[] = [
    {
      key: 'name',
      header: t('sweeps.name'),
      cell: (row) => <span className="text-ink">{row.name}</span>,
    },
    {
      key: 'template',
      header: t('training.template'),
      cell: (row) => <span className="font-mono text-2xs">{row.template_key}</span>,
    },
    {
      key: 'strategy',
      header: t('sweeps.strategy'),
      cell: (row) => <Badge tone="neutral">{t(`sweeps.strategies.${row.strategy}`)}</Badge>,
    },
    {
      key: 'trials',
      header: t('sweeps.trials'),
      align: 'right',
      cell: (row) => (
        <span className="font-mono text-2xs">
          {row.queued_trials}/{row.requested_trials}
        </span>
      ),
    },
    {
      key: 'status',
      header: t('sweeps.status'),
      cell: (row) => <SweepStatusBadge status={row.status} />,
    },
    {
      key: 'created',
      header: t('audit.timestamp'),
      align: 'right',
      cell: (row) => <span className="text-2xs">{formatDateTime(row.created_at)}</span>,
    },
  ]

  return (
    <>
      <PageHeader
        title={t('sweeps.title')}
        description={t('sweeps.subtitle')}
        actions={
          canTrain && (
            <Link to="/app/sweeps/new" aria-disabled={!projectId}>
              <Button size="sm" variant="primary" disabled={!projectId}>
                <Plus className="h-3.5 w-3.5" />
                {t('sweeps.create')}
              </Button>
            </Link>
          )
        }
      />
      <PageBody className="space-y-4">
        <Alert tone="info" title={t('sweeps.designTitle')}>
          {t('sweeps.designHint')}
        </Alert>

        <Panel>
          <PanelHeader title={t('sweeps.list')} />
          <PanelBody>
            {isLoading ? (
              <LoadingPanel rows={4} />
            ) : (
              <DataTable
                columns={columns}
                rows={sweeps ?? []}
                rowKey={(row) => row.id}
                onRowClick={(row) => setSelected(row.id)}
                selectedKeys={selected ? new Set([selected]) : undefined}
                empty={
                  <EmptyState
                    icon={Sparkles}
                    title={t('sweeps.empty')}
                    description={t('sweeps.emptyHint')}
                  />
                }
              />
            )}
          </PanelBody>
        </Panel>

        {detail ? (
          <SweepDetailPanels
            detail={detail}
            onOpenJob={(id) => navigate(`/app/runs/${id}`)}
            onDeleted={() => {
              setDeletedId(detail.id)
              clearSelection()
            }}
          />
        ) : (
          // If the details cannot be fetched, the reason and "try again"; a user clicking
          // the row used to see nothing.
          detailError && <PageError error={detailError} onRetry={() => void refetchDetail()} />
        )}
      </PageBody>
    </>
  )
}

const ACTIVE_TRIAL = new Set(['queued', 'preparing', 'running', 'orphaned'])

function SweepStatusBadge({ status }: { status: string }) {
  const { t, i18n } = useTranslation()
  const key = `sweeps.statuses.${status}`
  const tone = status === 'completed' ? 'ok' : status === 'failed' ? 'warn' : 'signal'
  return <Badge tone={tone}>{i18n.exists(key) ? t(key as never) : status}</Badge>
}

/**
 * The sweep's name, status and actions: change the ranking metric, stop.
 *
 * The only way to stop a sweep used to be cancelling every trial one by one;
 * if the metric was chosen wrong (`eval/loss` on the table template) the sweep
 * finished without ranking any trial and there was no way to fix it.
 */
function SweepActions({ detail, onDeleted }: { detail: SweepDetail; onDeleted: () => void }) {
  const { t } = useTranslation()
  // Stop and metric need `training:run`, delete `training:delete` (maintainer, owner).
  const canTrain = useAuthStore((state) => state.can('training:run', detail.project_id))
  const canDelete = useAuthStore((state) => state.can('training:delete', detail.project_id))
  const [confirmOpen, setConfirmOpen] = useState(false)
  const [deleteOpen, setDeleteOpen] = useState(false)
  const updateSweep = useUpdateSweep(detail.id)
  const cancelSweep = useCancelSweep(detail.id)
  const deleteSweep = useDeleteSweep(detail.id, { onDeleted })
  const summary = detail.summary
  // An old sweep's metric shows as selected even if it is not in the template's list.
  const options = [...new Set([detail.metric_key, ...(summary?.metric_options ?? [])])]
  const active = (summary?.trials ?? []).filter((trial) => ACTIVE_TRIAL.has(trial.status)).length

  async function changeMetric(metricKey: string) {
    try {
      await updateSweep.mutateAsync({ metric_key: metricKey })
      toast('ok', t('sweeps.metricChanged'))
    } catch (exception) {
      toast('danger', exception instanceof ApiError ? exception.message : t('errors.unknown'))
    }
  }

  async function cancel() {
    try {
      await cancelSweep.mutateAsync({})
      toast('ok', t('sweeps.cancelled'))
      setConfirmOpen(false)
    } catch (exception) {
      toast('danger', exception instanceof ApiError ? exception.message : t('errors.unknown'))
    }
  }

  async function remove(confirmName: string, reason: string) {
    try {
      const result = await deleteSweep.mutateAsync({
        confirm_name: confirmName,
        reason: reason.trim() || undefined,
      })
      toast(
        'ok',
        t('sweeps.deleted'),
        t(result.kept_trials ? 'sweeps.deletedDetail' : 'sweeps.deletedDetailNoneKept', {
          deleted: result.deleted_trials,
          kept: result.kept_trials,
        }),
      )
      setDeleteOpen(false)
    } catch (exception) {
      toast('danger', exception instanceof ApiError ? exception.message : t('errors.unknown'))
    }
  }

  return (
    <Panel>
      <PanelHeader
        title={
          <span className="inline-flex items-center gap-2">
            {detail.name}
            <SweepStatusBadge status={detail.status} />
          </span>
        }
        description={`${detail.template_key} · ${formatDateTime(detail.created_at)}`}
        actions={
          active > 0
            ? canTrain && (
                <Button size="sm" variant="outline" onClick={() => setConfirmOpen(true)}>
                  <Square className="h-3.5 w-3.5" />
                  {t('sweeps.cancel')}
                </Button>
              )
            : // A sweep with a pending or running trial is not deleted; it is stopped first.
              canDelete && (
                <Button size="sm" variant="ghost" onClick={() => setDeleteOpen(true)}>
                  <Trash2 className="h-3.5 w-3.5" />
                  {t('sweeps.delete')}
                </Button>
              )
        }
      />
      <PanelBody>
        <Field label={t('sweeps.rankBy')} hint={t('sweeps.rankByHint')} className="max-w-sm">
          <Select
            value={detail.metric_key}
            onChange={(event) => void changeMetric(event.target.value)}
            disabled={!canTrain || updateSweep.isPending}
          >
            {options.map((option) => (
              <option key={option} value={option}>
                {option}
              </option>
            ))}
          </Select>
        </Field>
      </PanelBody>
      <ConfirmActionDialog
        open={confirmOpen}
        onClose={() => setConfirmOpen(false)}
        onConfirm={() => void cancel()}
        title={t('sweeps.cancelTitle')}
        description={t('sweeps.cancelDescription', { count: active })}
        consequence={t('sweeps.cancelConsequence')}
        confirmLabel={t('sweeps.cancel')}
        loading={cancelSweep.isPending}
      />
      <ConfirmDeleteDialog
        open={deleteOpen}
        onClose={() => setDeleteOpen(false)}
        onConfirm={(confirmName, reason) => void remove(confirmName, reason)}
        title={t('sweeps.deleteTitle')}
        description={t('sweeps.deleteDescription')}
        expectedName={detail.name}
        loading={deleteSweep.isPending}
      />
    </Panel>
  )
}

function SweepDetailPanels({
  detail,
  onOpenJob,
  onDeleted,
}: {
  detail: SweepDetail
  onOpenJob: (jobId: string) => void
  onDeleted: () => void
}) {
  const { t, i18n } = useTranslation()
  const summary = detail.summary
  const trials = summary?.trials ?? []
  const failureLabel = (code: string) => {
    const key = `training.errorCodes.${code}`
    return i18n.exists(key) ? String(t(key as never)) : code
  }
  const rejected = detail.rejected_json ?? []
  const sweptKeys = Object.keys(detail.search_space_json ?? {})

  const columns: Column<SweepTrial>[] = [
    {
      key: 'rank',
      header: t('sweeps.rank'),
      cell: (row) =>
        // A trial without a score is not ranked. "Bad result" and "no result"
        // are not the same thing; writing 0 for the second would be wrong.
        row.rank === null ? (
          <span className="text-ink-faint">—</span>
        ) : (
          <Badge tone={row.rank === 1 ? 'ok' : 'neutral'}>{row.rank}</Badge>
        ),
    },
    {
      key: 'value',
      header: summary?.metric_key ?? t('sweeps.metric'),
      align: 'right',
      cell: (row) =>
        row.metric_value === null ? (
          <span className="text-ink-faint">{t('sweeps.noMetric')}</span>
        ) : (
          <span className="font-mono text-ink">{formatDecimal(row.metric_value, 6)}</span>
        ),
    },
    {
      key: 'config',
      header: t('sweeps.configuration'),
      cell: (row) => (
        // ONLY the fields the sweep changes are shown.
        // `config` is the WHOLE resolved configuration (25 fields);
        // printing all of it makes the row unreadable and loses the
        // changed value among the unchanged ones. The full config is
        // one click away, in the trial's run details.
        <span className="flex flex-wrap gap-1">
          {sweptKeys.map((key) => (
            <Badge key={key} tone="outline">
              <span className="font-mono text-2xs">
                {key}={formatConfigValue(row.config?.[key])}
              </span>
            </Badge>
          ))}
        </span>
      ),
    },
    {
      key: 'status',
      header: t('infrastructure.status'),
      cell: (row) => (
        <span className="flex flex-wrap items-center gap-1">
          <JobStatusBadge status={row.status} />
          {/* Shrunk retry after OOM: its config is a setting the sweep
              did not produce (batch may have been halved). */}
          {row.retry_of_job_id && (
            <Badge tone="warn" data-testid="trial-downscaled-retry">
              {t('sweeps.downscaledRetry')}
            </Badge>
          )}
        </span>
      ),
    },
    {
      key: 'duration',
      header: t('training.duration'),
      align: 'right',
      cell: (row) => <span className="text-2xs">{formatDuration(row.duration_seconds)}</span>,
    },
    {
      key: 'open',
      header: '',
      align: 'right',
      cell: () => <ArrowUpRight className="h-3.5 w-3.5 text-ink-faint" />,
    },
  ]

  return (
    <div className="space-y-4">
      <SweepActions detail={detail} onDeleted={onDeleted} />

      {/* The trials finished but none produced the ranking metric: the table would
          stay empty with no visible reason. The produced metrics are offered as options. */}
      {summary?.metric_missing && (
        <Alert tone="warn" title={t('sweeps.metricMissing', { metric: detail.metric_key })}>
          {t('sweeps.metricMissingHint', {
            options: (summary.reported_metrics ?? []).join(', ') || '—',
          })}
        </Alert>
      )}

      {/* If the winner's margin is narrow, it is said AT THE TOP. If the user sees
          the table first and reads the warning later, the decision is already made. */}
      {summary?.margin_is_narrow && (
        <Alert tone="warn" title={t('sweeps.narrowMargin')}>
          {t('sweeps.narrowMarginHint', {
            margin: formatDecimal(summary.margin, 6),
            range: formatDecimal(summary.range, 6),
          })}
          {/* How many candidates could not really be told apart. If the "winner" is
              presented alone, these candidates become invisible. */}
          {(summary.indistinguishable_count ?? 0) > 0 && (
            <p className="mt-1">
              {t('sweeps.indistinguishable', { count: summary.indistinguishable_count })}
            </p>
          )}
        </Alert>
      )}

      {/* Dropped trials are NOT skipped SILENTLY. The winner of a sweep where half
          the trials died with OOM is the winner of the SURVIVORS, not of the search. */}
      {(summary?.failures?.count ?? 0) > 0 && (
        <Alert tone="warn" title={t('sweeps.failedTrials', { count: summary!.failures!.count })}>
          {Object.entries(summary!.failures!.by_code)
            .map(([code, count]) => `${failureLabel(code)}: ${count}`)
            .join(' · ')}
        </Alert>
      )}

      <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
        <Stat
          label={t('sweeps.best')}
          value={
            summary?.best?.metric_value === undefined || summary?.best?.metric_value === null
              ? '—'
              : formatDecimal(summary.best.metric_value, 6)
          }
          tone={summary?.margin_is_narrow ? 'warn' : 'signal'}
          hint={summary?.metric_key}
        />
        <Stat
          label={t('sweeps.margin')}
          value={summary?.margin === undefined ? '—' : formatDecimal(summary.margin, 6)}
          hint={t('sweeps.marginHint')}
        />
        <Stat
          label={t('sweeps.range')}
          value={summary?.range === undefined ? '—' : formatDecimal(summary.range, 6)}
          hint={t('sweeps.rangeHint')}
        />
        <Stat
          label={t('sweeps.scored')}
          value={`${formatNumber(summary?.scored_count ?? 0)} / ${formatNumber(summary?.trial_count ?? 0)}`}
          hint={t('sweeps.scoredHint')}
        />
      </div>

      {/* Budget and reproducibility: the cost of the search and everything needed
          to reproduce it. */}
      {(summary?.budget || summary?.reproduction) && (
        <Panel>
          <PanelHeader title={t('sweeps.budgetAndReproduction')} />
          <PanelBody>
            <dl className="grid gap-x-6 gap-y-1 text-xs sm:grid-cols-2 lg:grid-cols-3">
              {summary.budget?.total_seconds !== null &&
                summary.budget?.total_seconds !== undefined && (
                  <>
                    <SweepFact
                      label={t('sweeps.totalTime')}
                      value={formatDuration(summary.budget.total_seconds)}
                    />
                    <SweepFact
                      label={t('sweeps.meanTime')}
                      value={formatDuration(summary.budget.mean_seconds)}
                    />
                    <SweepFact
                      label={t('sweeps.maxTime')}
                      value={formatDuration(summary.budget.max_seconds)}
                    />
                  </>
                )}
              {summary.reproduction && (
                <>
                  <SweepFact
                    label={t('sweeps.strategy')}
                    value={summary.reproduction.strategy ?? '—'}
                  />
                  <SweepFact
                    label={t('sweeps.seed')}
                    value={String(summary.reproduction.seed ?? '—')}
                  />
                  <SweepFact
                    label={t('sweeps.queuedOfRequested')}
                    value={`${summary.reproduction.queued_trials ?? 0} / ${summary.reproduction.requested_trials ?? 0}`}
                  />
                </>
              )}
            </dl>
            {(summary.reproduction?.rejected_count ?? 0) > 0 && (
              <Alert tone="info" className="mt-3">
                {t('sweeps.rejectedCombinations', {
                  count: summary.reproduction!.rejected_count,
                })}
              </Alert>
            )}
          </PanelBody>
        </Panel>
      )}

      {/* If no trial was scored there is no line to draw; no empty panel is shown. */}
      {trials.length >= 2 && sweptKeys.length > 0 && (summary?.scored_count ?? 0) > 0 && (
        <Panel>
          <PanelHeader title={t('sweeps.parallel')} description={t('sweeps.parallelHint')} />
          <PanelBody>
            <ParallelCoordinates
              // Only the swept fields become axes; the resolved config
              // has 25 fields and the fixed ones carry no information.
              trials={trials.map((trial) => ({
                ...trial,
                config: Object.fromEntries(sweptKeys.map((key) => [key, trial.config?.[key]])),
              }))}
              metricKey={summary?.metric_key ?? ''}
              lowerIsBetter={Boolean(summary?.lower_is_better)}
              labels={{
                best: t('sweeps.best'),
                unscored: t('sweeps.noMetric'),
                worse: t('sweeps.worse'),
                better: t('sweeps.better'),
              }}
            />
          </PanelBody>
        </Panel>
      )}

      <Panel>
        <PanelHeader title={t('sweeps.leaderboard')} description={t('sweeps.leaderboardHint')} />
        <PanelBody>
          <DataTable
            columns={columns}
            rows={trials}
            rowKey={(row) => row.job_id}
            onRowClick={(row) => onOpenJob(row.job_id)}
            empty={
              <EmptyState title={t('sweeps.noTrials')} description={t('sweeps.noTrialsHint')} />
            }
          />
        </PanelBody>
      </Panel>

      <div className="grid gap-4 lg:grid-cols-2">
        <Panel>
          <PanelHeader title={t('sweeps.definition')} />
          <PanelBody className="space-y-3">
            <KeyValue
              columns={2}
              items={[
                { label: t('sweeps.strategy'), value: t(`sweeps.strategies.${detail.strategy}`) },
                {
                  label: t('sweeps.seed'),
                  value: <span className="font-mono">{detail.seed}</span>,
                },
                {
                  label: t('sweeps.metric'),
                  value: <span className="font-mono">{detail.metric_key}</span>,
                },
                {
                  label: t('training.template'),
                  value: <span className="font-mono">{detail.template_key}</span>,
                },
              ]}
            />
            <div>
              <p className="label-caps mb-1.5">{t('sweeps.searchSpace')}</p>
              <Code className="block whitespace-pre-wrap text-2xs">
                {JSON.stringify(detail.search_space_json, null, 2)}
              </Code>
            </div>
          </PanelBody>
        </Panel>

        <Panel>
          <PanelHeader
            title={t('sweeps.rejected')}
            description={t('sweeps.rejectedHint')}
            actions={<Badge tone={rejected.length ? 'warn' : 'ok'}>{rejected.length}</Badge>}
          />
          <PanelBody>
            {rejected.length === 0 ? (
              <EmptyState title={t('sweeps.noRejected')} description={t('sweeps.noRejectedHint')} />
            ) : (
              <div className="space-y-2">
                {rejected.map((entry, index) => (
                  <div key={index} className="rounded-sm border border-line px-3 py-2">
                    <p className="flex items-start justify-between gap-2 text-xs text-ink">
                      {/* The server's reason is ASCII Turkish; code and
                          preflight problems are built in the UI language. */}
                      <span>
                        {entry.code
                          ? localizeApiError(entry.code, entry.reason ?? '', entry.detail ?? {})
                          : (entry.reason ?? t('errors.unknown'))}
                      </span>
                      {entry.code && (
                        <Badge tone="outline">
                          <span className="font-mono text-2xs">{entry.code}</span>
                        </Badge>
                      )}
                    </p>
                    {(entry.issues?.length ?? 0) > 0 && (
                      <ul className="mt-1 list-disc space-y-0.5 pl-4 text-2xs text-ink-muted">
                        {entry.issues!.map((issue) => (
                          <li key={issue.code}>{issueText(issue)}</li>
                        ))}
                      </ul>
                    )}
                    {/* The rejected COMBINATION is shown, not the whole
                        resolved config: the user must see which
                        value caused the rejection. */}
                    {entry.overrides && (
                      <Code className="mt-1 block whitespace-pre-wrap text-2xs">
                        {JSON.stringify(entry.overrides)}
                      </Code>
                    )}
                  </div>
                ))}
              </div>
            )}
          </PanelBody>
        </Panel>
      </div>
    </div>
  )
}

function SweepFact({ label, value }: { label: string; value: string }) {
  return (
    <div className="flex items-baseline justify-between gap-3 border-b border-line/50 py-1">
      <dt className="shrink-0 text-ink-faint">{label}</dt>
      <dd className="truncate text-right tabular-nums text-ink">{value}</dd>
    </div>
  )
}
