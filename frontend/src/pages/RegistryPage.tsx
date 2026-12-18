import { Boxes, ShieldCheck } from 'lucide-react'
import { useState } from 'react'
import { useTranslation } from 'react-i18next'
import { Link, useNavigate } from 'react-router-dom'
import { ModelsViewSwitch } from '@/components/domain/ModelsViewSwitch'
import { MockBadge, ModelStatusBadge } from '@/components/domain/StatusBadge'
import { PageError } from '@/components/domain/PageError'
import { PrimaryMetricValue } from '@/components/domain/PrimaryMetricValue'
import { PageBody, PageHeader } from '@/components/layout/AppShell'
import {
  Alert,
  Badge,
  Checkbox,
  Code,
  EmptyState,
  LoadingPanel,
  Panel,
  Select,
  Stat,
} from '@/components/ui'
import { Column, DataTable, Pagination } from '@/components/ui/table'
import { useRegistry, useRegistryCounts } from '@/hooks/queries'
import { formatDateTime } from '@/lib/format'
import { useUiStore } from '@/store/ui'
import type { ModelVersionDetail } from '@/lib/types'

const STATUSES = ['draft', 'validated', 'promoted', 'archived'] as const

export default function RegistryPage() {
  const { t } = useTranslation()
  const navigate = useNavigate()
  const projectId = useUiStore((state) => state.activeProjectId)
  const [status, setStatus] = useState('')
  const [includeMock, setIncludeMock] = useState(true)
  const [offset, setOffset] = useState(0)
  const limit = 25

  const { data, isLoading, error, refetch } = useRegistry({
    project_id: projectId ?? undefined,
    status: status ? [status] : undefined,
    include_mock: includeMock,
    limit,
    offset,
  })

  // The cards come from SERVER totals: they used to be counted from only the 25
  // rows on the visible page, and promoted/demo records on page 2 were ignored.
  const counts = useRegistryCounts({
    project_id: projectId ?? undefined,
    status: status ? [status] : undefined,
    include_mock: includeMock,
    listTotal: data?.total,
  })
  const promotedCount = counts.promoted ?? 0

  const columns: Column<ModelVersionDetail>[] = [
    {
      key: 'model',
      header: t('models.name'),
      cell: (row) => (
        <Link
          to={`/app/models/versions/${row.id}`}
          className="flex items-center gap-2 text-ink hover:text-signal"
        >
          <span className="truncate font-medium">{row.model_name ?? '—'}</span>
          <Code>v{row.version_no}</Code>
          {row.is_mock && <MockBadge />}
        </Link>
      ),
    },
    {
      key: 'status',
      header: t('registry.filterStatus'),
      cell: (row) => <ModelStatusBadge status={row.status} />,
    },
    {
      key: 'base',
      header: t('models.baseModel'),
      cell: (row) => <span className="text-2xs">{row.base_model_name ?? '—'}</span>,
    },
    {
      key: 'license',
      header: t('models.license'),
      cell: (row) =>
        row.base_model_license ? (
          <span className="text-2xs">{row.base_model_license}</span>
        ) : (
          <Badge tone="warn">{t('models.licenseMissing')}</Badge>
        ),
    },
    {
      // It used to show "the first key", which was often `epoch 3,00`.
      // The primary metric and its direction are decided on the server.
      key: 'metrics',
      header: t('insights.metric.primary'),
      align: 'right',
      cell: (row) => <PrimaryMetricValue metric={row.primary_metric} />,
    },
    {
      key: 'promoted',
      header: t('models.promote'),
      align: 'right',
      hideOnMobile: true,
      cell: (row) => (
        <span className="whitespace-nowrap text-2xs">
          {row.promoted_at ? formatDateTime(row.promoted_at) : '—'}
        </span>
      ),
    },
  ]

  return (
    <>
      <PageHeader
        title={t('registry.title')}
        description={t('registry.subtitle')}
        actions={<ModelsViewSwitch active="versions" />}
      />
      <PageBody className="space-y-4">
        <div className="grid gap-3 sm:grid-cols-3">
          <Stat
            label={t('models.statuses.promoted')}
            value={promotedCount}
            tone="ok"
            hint={
              promotedCount === 0 ? (
                t('registry.noPromoted')
              ) : (
                <span className="flex items-center gap-1">
                  <ShieldCheck className="h-3 w-3" />
                  {counts.latestPromoted?.model_name}
                </span>
              )
            }
          />
          <Stat label={t('app.total')} value={data?.total ?? 0} />
          <Stat
            label={t('app.demoBadge')}
            value={counts.demo ?? '—'}
            tone="warn"
            hint={t('app.demoTooltip')}
          />
        </div>

        <div className="flex flex-wrap items-center gap-3">
          <Select
            value={status}
            onChange={(event) => {
              setStatus(event.target.value)
              setOffset(0)
            }}
            className="h-9 w-48"
            aria-label={t('registry.filterStatus')}
          >
            <option value="">{t('app.all')}</option>
            {STATUSES.map((value) => (
              <option key={value} value={value}>
                {t(`models.statuses.${value}`)}
              </option>
            ))}
          </Select>
          <Checkbox
            checked={includeMock}
            onChange={(event) => setIncludeMock(event.target.checked)}
            label={t('registry.includeMock')}
          />
        </div>

        {!projectId && <Alert tone="warn">{t('projects.emptyBody')}</Alert>}
        {isLoading && <LoadingPanel rows={5} />}
        {error && !data && <PageError error={error} onRetry={() => void refetch()} />}

        {data && (
          <Panel>
            <DataTable
              columns={columns}
              rows={data.items}
              rowKey={(row) => row.id}
              onRowClick={(row) => navigate(`/app/models/versions/${row.id}`)}
              empty={
                <EmptyState
                  icon={Boxes}
                  title={t('registry.emptyTitle')}
                  description={t('registry.emptyBody')}
                />
              }
            />
            <Pagination total={data.total} limit={limit} offset={offset} onChange={setOffset} />
          </Panel>
        )}
      </PageBody>
    </>
  )
}
