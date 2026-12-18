import { Activity, GitCompare, Plus, X } from 'lucide-react'
import { useState } from 'react'
import { useTranslation } from 'react-i18next'
import { Link, useNavigate, useSearchParams } from 'react-router-dom'
import { PrimaryMetricValue } from '@/components/domain/PrimaryMetricValue'
import { JobStatusBadge, MockBadge } from '@/components/domain/StatusBadge'
import { PageError } from '@/components/domain/PageError'
import { PageBody, PageHeader } from '@/components/layout/AppShell'
import {
  Badge,
  Button,
  EmptyState,
  Input,
  LoadingPanel,
  Panel,
  Select,
  SelectCheckbox,
} from '@/components/ui'
import { Column, DataTable, Pagination } from '@/components/ui/table'
import { SavedViewsControl } from '@/components/domain/SavedViewsControl'
import { useJobs, useTemplates } from '@/hooks/queries'
import { formatDuration, formatRelative, formatVram } from '@/lib/format'
import { templateName } from '@/lib/templateName'
import { useAuthStore } from '@/store/auth'
import { useUiStore } from '@/store/ui'
import type { TrainingJob } from '@/lib/types'

const STATUS_OPTIONS = [
  'queued',
  'preparing',
  'running',
  'completed',
  'failed',
  'cancelled',
  'orphaned',
] as const

const ACTIVE = new Set(['queued', 'preparing', 'running'])

/** The comparison page shows at most this many runs. */
const MAX_COMPARE = 5

function StatusCell({ row }: { row: TrainingJob }) {
  const { t, i18n } = useTranslation()
  let detail: React.ReactNode = null
  if (row.status === 'failed') {
    // A failed run shows the ERROR, not the stage ("Model yukleniyor");
    // the user used to be unable to tell whether it was a stage or an error.
    const code = row.error_code && `training.errorCodes.${row.error_code}`
    detail = (
      <span
        className="block max-w-56 truncate text-2xs text-danger"
        title={row.error_message ?? undefined}
      >
        {code && i18n.exists(code) ? t(code as never) : (row.error_message ?? row.error_code ?? '')}
      </span>
    )
  } else if (ACTIVE.has(row.status)) {
    detail = (
      <span className="block text-2xs text-ink-faint">
        {t(`training.stages.${row.stage}` as never)}
      </span>
    )
  }
  return (
    <div className="space-y-0.5">
      <JobStatusBadge status={row.status} />
      {detail}
    </div>
  )
}

export default function RunsPage() {
  const { t } = useTranslation()
  const navigate = useNavigate()
  const [params, setParams] = useSearchParams()
  const projectId = useUiStore((state) => state.activeProjectId)
  const canTrain = useAuthStore((state) => state.can('training:run', projectId))
  // The status filter also comes from the URL: the "basarisiz egitimleri
  // goster" link on the dashboard opens the filtered list.
  const [status, setStatusState] = useState(() => {
    const value = params.get('status') ?? ''
    return (STATUS_OPTIONS as readonly string[]).includes(value) ? value : ''
  })
  const [template, setTemplate] = useState('')
  const [search, setSearch] = useState('')
  const [offset, setOffset] = useState(0)
  const { data: templates } = useTemplates()
  const [selected, setSelected] = useState<Set<string>>(new Set())
  const limit = 25

  function setStatus(value: string) {
    setStatusState(value)
    const next = new URLSearchParams(params)
    if (value) next.set('status', value)
    else next.delete('status')
    setParams(next, { replace: true })
  }

  const { data, isLoading, error, refetch } = useJobs(
    {
      project_id: projectId ?? undefined,
      status: status ? [status] : undefined,
      template_key: template || undefined,
      search: search.trim() || undefined,
      limit,
      offset,
    },
    {
      // Polled often while a job is running, rarely otherwise.
      refetchInterval: (query) =>
        query.state.data?.items.some((item) => ACTIVE.has(item.status)) ? 8000 : 30_000,
    },
  )

  function toggleSelection(id: string, checked: boolean) {
    setSelected((previous) => {
      const next = new Set(previous)
      if (!checked) next.delete(id)
      else if (next.size < MAX_COMPARE) next.add(id)
      return next
    })
  }

  const full = selected.size >= MAX_COMPARE

  const columns: Column<TrainingJob>[] = [
    {
      key: 'select',
      header: (
        <span className="sr-only">{t('insights.runs.selected', { count: selected.size })}</span>
      ),
      width: '40px',
      cell: (row) => {
        const checked = selected.has(row.id)
        return (
          <SelectCheckbox
            checked={checked}
            onCheckedChange={(value) => toggleSelection(row.id, value)}
            disabled={!checked && full}
            title={!checked && full ? t('insights.runs.selectionFull') : undefined}
            aria-label={t('insights.runs.selectRun', { name: row.name })}
          />
        )
      },
    },
    {
      key: 'name',
      header: t('training.jobName'),
      primary: true,
      cell: (row) => (
        <div className="flex items-center gap-2">
          <Link
            to={`/app/runs/${row.id}`}
            onClick={(event) => event.stopPropagation()}
            className="truncate font-medium text-ink hover:text-signal"
          >
            {row.name}
          </Link>
          {row.is_mock && <MockBadge />}
          {row.retry_of_job_id && <Badge tone="warn">{t('training.autoDownscaled')}</Badge>}
        </div>
      ),
    },
    {
      key: 'status',
      header: t('infrastructure.status'),
      cell: (row) => <StatusCell row={row} />,
    },
    {
      key: 'primary',
      header: t('insights.metric.primary'),
      align: 'right',
      cell: (row) =>
        ACTIVE.has(row.status) && !row.primary_metric ? (
          <span className="text-2xs text-ink-faint">—</span>
        ) : (
          <PrimaryMetricValue metric={row.primary_metric} />
        ),
    },
    {
      key: 'template',
      header: t('training.template'),
      cell: (row) => <span className="font-mono text-2xs">{row.template_key}</span>,
    },
    {
      key: 'vram',
      header: t('training.estimatedVram'),
      align: 'right',
      hideOnMobile: true,
      cell: (row) => (
        <span className="whitespace-nowrap font-mono text-2xs">
          {formatVram(row.estimated_vram_mb)}
        </span>
      ),
    },
    {
      key: 'duration',
      header: t('training.duration'),
      align: 'right',
      hideOnMobile: true,
      cell: (row) => (
        <span className="whitespace-nowrap">
          {row.started_at && row.finished_at
            ? formatDuration(
                (new Date(row.finished_at).getTime() - new Date(row.started_at).getTime()) / 1000,
              )
            : '—'}
        </span>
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

  const compareHref = `/app/runs/compare?jobs=${[...selected].join(',')}`

  return (
    <>
      <PageHeader
        title={t('training.title')}
        description={t('training.subtitle')}
        actions={
          canTrain && (
            <Link to="/app/runs/new">
              <Button size="sm" variant="primary">
                <Plus className="h-3.5 w-3.5" />
                {t('training.start')}
              </Button>
            </Link>
          )
        }
      />
      {/* No bottom spacing is added: the selection bar is sticky in the flow and takes
          its own space. 96 px of empty space used to always remain. */}
      <PageBody className="space-y-4">
        {/* Labelled filters: both dropdowns used to say only "Tumu";
            it was not clear which was status and which was template. */}
        <div className="flex flex-wrap items-end gap-3">
          <label className="flex flex-col gap-1">
            <span className="label-caps">{t('insights.runs.status')}</span>
            <Select
              value={status}
              onChange={(event) => {
                setStatus(event.target.value)
                setOffset(0)
              }}
              className="h-9 w-44"
              aria-label={t('insights.runs.status')}
            >
              <option value="">{t('insights.runs.allStatuses')}</option>
              {STATUS_OPTIONS.map((value) => (
                <option key={value} value={value}>
                  {t(`training.statuses.${value}`)}
                </option>
              ))}
            </Select>
          </label>
          <label className="flex flex-col gap-1">
            <span className="label-caps">{t('insights.runs.template')}</span>
            <Select
              value={template}
              onChange={(event) => {
                setTemplate(event.target.value)
                setOffset(0)
              }}
              className="h-9 w-52"
              aria-label={t('insights.runs.template')}
            >
              <option value="">{t('insights.runs.allTemplates')}</option>
              {/* Name in the UI language: the server name is ASCII Turkish and the
                  English UI showed "Metin Siniflandirma" in the filter. */}
              {(templates ?? []).map((item) => (
                <option key={item.key} value={item.key}>
                  {templateName(item)}
                </option>
              ))}
            </Select>
          </label>
          <label className="flex flex-col gap-1">
            <span className="label-caps">{t('app.search')}</span>
            <Input
              value={search}
              onChange={(event) => {
                setSearch(event.target.value)
                setOffset(0)
              }}
              placeholder={t('training.jobName')}
              aria-label={t('app.search')}
              className="h-9 w-48"
            />
          </label>
          <SavedViewsControl
            page="runs"
            current={{ status, template, search }}
            onApply={(view) => {
              setStatus(String(view.status ?? ''))
              setTemplate(String(view.template ?? ''))
              setSearch(String(view.search ?? ''))
              setOffset(0)
            }}
          />
          <p className="ml-auto self-center text-2xs text-ink-faint">{t('training.compareHint')}</p>
        </div>

        {isLoading && <LoadingPanel rows={6} />}
        {error && !data && <PageError error={error} onRetry={() => void refetch()} />}

        {data && (
          <Panel>
            <DataTable
              columns={columns}
              rows={data.items}
              rowKey={(row) => row.id}
              onRowClick={(row) => navigate(`/app/runs/${row.id}`)}
              selectedKeys={selected}
              empty={
                <EmptyState
                  icon={Activity}
                  title={t('training.emptyTitle')}
                  description={t('training.emptyBody')}
                  action={
                    canTrain && (
                      <Link to="/app/runs/new">
                        <Button size="sm" variant="primary">
                          {t('training.start')}
                        </Button>
                      </Link>
                    )
                  }
                />
              }
            />
            <Pagination total={data.total} limit={limit} offset={offset} onChange={setOffset} />
          </Panel>
        )}

        {/* Selection bar (Linear/MLflow pattern): the button says what will happen. */}
        {selected.size > 0 && (
          <div
            role="region"
            aria-label={t('insights.runs.selected', { count: selected.size })}
            className="sticky bottom-4 z-20 mx-auto flex w-fit max-w-full flex-wrap items-center gap-3 rounded-panel border border-line-strong bg-surface-raised px-4 py-2 shadow-pop"
          >
            <span className="text-xs text-ink-muted" aria-live="polite">
              {t('insights.runs.selected', { count: selected.size })}
            </span>
            {selected.size >= 2 ? (
              <Link to={compareHref}>
                <Button size="sm" variant="primary">
                  <GitCompare className="h-3.5 w-3.5" />
                  {t('insights.runs.compareSelected', { count: selected.size })}
                </Button>
              </Link>
            ) : (
              <Button size="sm" variant="primary" disabled>
                <GitCompare className="h-3.5 w-3.5" />
                {t('insights.runs.compareSelected', { count: selected.size })}
              </Button>
            )}
            <Button size="sm" variant="ghost" onClick={() => setSelected(new Set())}>
              <X className="h-3.5 w-3.5" />
              {t('insights.runs.clearSelection')}
            </Button>
          </div>
        )}
      </PageBody>
    </>
  )
}
