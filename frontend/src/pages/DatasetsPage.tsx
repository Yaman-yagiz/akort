import { Database, Download, Plus, Search } from 'lucide-react'
import { useState } from 'react'
import { useTranslation } from 'react-i18next'
import { Link, useNavigate } from 'react-router-dom'
import { ClassificationBadge, DatasetStatusBadge } from '@/components/domain/StatusBadge'
import { PageError } from '@/components/domain/PageError'
import { PageBody, PageHeader } from '@/components/layout/AppShell'
import { ImportDatasetDialog } from '@/components/domain/ImportDatasetDialog'
import { Badge, Button, EmptyState, Input, LoadingPanel, Panel, Select } from '@/components/ui'
import { Column, DataTable, Pagination } from '@/components/ui/table'
import { useDatasets, type DatasetListItem } from '@/hooks/queries'
import { formatDate, formatNumber } from '@/lib/format'
import { useAuthStore } from '@/store/auth'
import { useUiStore } from '@/store/ui'
import type { DatasetVersion } from '@/lib/types'

const MODALITIES = ['text', 'audio', 'image', 'tabular'] as const

/**
 * The latest version and the version count come with the list response; no
 * separate request is made per row. If there are several versions, all of them
 * are in the dataset's Versions tab (deep link).
 */
function LatestVersionCell({ row }: { row: DatasetListItem }) {
  const { t } = useTranslation()
  const latest: DatasetVersion | null | undefined = row.latest_version
  const count = row.version_count ?? 0
  if (!latest) return <span className="text-ink-faint">—</span>
  return (
    <div className="flex flex-wrap items-center gap-x-2 gap-y-0.5">
      <span className="font-mono text-2xs">v{latest.version_no}</span>
      <DatasetStatusBadge status={latest.status} />
      {latest.row_count !== null && (
        <span className="whitespace-nowrap font-mono text-2xs text-ink-faint">
          {t('insights.datasets.rows', { count: latest.row_count })}
        </span>
      )}
      {count > 1 && (
        <Link
          to={`/app/datasets/${row.id}?tab=versions`}
          onClick={(event) => event.stopPropagation()}
          className="whitespace-nowrap text-2xs text-signal hover:underline"
        >
          {t('datasets.listAllVersions', { count })}
        </Link>
      )}
    </div>
  )
}

export default function DatasetsPage() {
  const { t } = useTranslation()
  const navigate = useNavigate()
  const projectId = useUiStore((state) => state.activeProjectId)
  const canAddData = useAuthStore((state) => state.can('dataset:write', projectId))
  const [importOpen, setImportOpen] = useState(false)
  const [search, setSearch] = useState('')
  const [modality, setModality] = useState('')
  const [offset, setOffset] = useState(0)
  const limit = 25

  const { data, isLoading, error, refetch } = useDatasets({
    project_id: projectId ?? undefined,
    search: search || undefined,
    modality: modality || undefined,
    limit,
    offset,
  })

  const columns: Column<DatasetListItem>[] = [
    {
      key: 'name',
      header: t('datasets.name'),
      cell: (row) => (
        <Link to={`/app/datasets/${row.id}`} className="text-ink hover:text-signal">
          <span className="font-medium">{row.name}</span>
          {row.description && (
            <span className="mt-0.5 block max-w-md truncate text-2xs text-ink-faint">
              {row.description}
            </span>
          )}
        </Link>
      ),
    },
    {
      key: 'modality',
      header: t('datasets.modality'),
      // An unknown modality is written as the value itself, not as a raw key.
      cell: (row) => (
        <Badge tone="outline">
          {t(`datasets.modalities.${row.modality}`, { defaultValue: row.modality })}
        </Badge>
      ),
    },
    {
      key: 'format',
      header: t('datasets.format'),
      cell: (row) => <span className="font-mono text-2xs">{row.dataset_format}</span>,
    },
    {
      key: 'classification',
      header: t('datasets.classification'),
      cell: (row) => <ClassificationBadge value={row.classification} />,
    },
    {
      key: 'version',
      header: t('datasets.version'),
      cell: (row) => <LatestVersionCell row={row} />,
    },
    {
      key: 'created',
      header: t('audit.timestamp'),
      align: 'right',
      cell: (row) => (
        <span className="whitespace-nowrap text-2xs">{formatDate(row.created_at)}</span>
      ),
    },
  ]

  return (
    <>
      <PageHeader
        title={t('datasets.title')}
        description={t('datasets.subtitle')}
        actions={
          canAddData && (
            <span className="flex gap-2">
              <Button variant="ghost" size="sm" onClick={() => setImportOpen(true)}>
                <Download className="h-3.5 w-3.5" />
                {t('datasets.import.start')}
              </Button>
              <Link to="/app/datasets/new">
                <Button variant="primary" size="sm">
                  <Plus className="h-3.5 w-3.5" />
                  {t('datasets.create')}
                </Button>
              </Link>
            </span>
          )
        }
      />
      <ImportDatasetDialog
        open={importOpen}
        onClose={() => setImportOpen(false)}
        projectId={projectId}
      />
      <PageBody className="space-y-4">
        <div className="flex flex-wrap items-center gap-2">
          <div className="relative min-w-[220px] flex-1">
            <Search
              className="pointer-events-none absolute left-2.5 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-ink-faint"
              aria-hidden
            />
            <Input
              value={search}
              onChange={(event) => {
                setSearch(event.target.value)
                setOffset(0)
              }}
              placeholder={t('app.search')}
              className="h-9 pl-8"
            />
          </div>
          <Select
            value={modality}
            onChange={(event) => {
              setModality(event.target.value)
              setOffset(0)
            }}
            className="h-9 w-40"
            aria-label={t('datasets.modality')}
          >
            <option value="">{t('app.all')}</option>
            {MODALITIES.map((value) => (
              <option key={value} value={value}>
                {t(`datasets.modalities.${value}`)}
              </option>
            ))}
          </Select>
        </div>

        {isLoading && <LoadingPanel rows={5} />}
        {/* Shown with the reason for the rejection (permission, network, server) and "tekrar dene";
            every error used to be the same "beklenmeyen hata" and could not be retried. */}
        {error && !data && <PageError error={error} onRetry={() => void refetch()} />}

        {data && (
          <Panel>
            <DataTable
              columns={columns}
              rows={data.items}
              rowKey={(row) => row.id}
              onRowClick={(row) => navigate(`/app/datasets/${row.id}`)}
              empty={
                <EmptyState
                  icon={Database}
                  title={t('datasets.emptyTitle')}
                  description={t('datasets.emptyBody')}
                  action={
                    canAddData && (
                      <Link to="/app/datasets/new">
                        <Button variant="primary" size="sm">
                          {t('datasets.create')}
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
        {data && data.total > 0 && (
          <p className="text-2xs text-ink-faint">
            {t('app.total')}: {formatNumber(data.total)}
          </p>
        )}
      </PageBody>
    </>
  )
}
