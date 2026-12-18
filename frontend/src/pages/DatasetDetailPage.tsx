import {
  AlertTriangle,
  Archive,
  ArrowLeft,
  Download,
  FileText,
  Pencil,
  Play,
  Plus,
  RefreshCw,
  Trash2,
  Upload,
} from 'lucide-react'
import { useRef, useState } from 'react'
import { useTranslation } from 'react-i18next'
import { useQueryClient } from '@tanstack/react-query'
import { DatasheetTab } from '@/components/domain/DatasheetTab'
import { MarkdownCardPanel } from '@/components/domain/MarkdownCardPanel'
import { Link, useNavigate, useParams, useSearchParams } from 'react-router-dom'
import { DistributionBar, HistogramChart } from '@/components/charts/SimpleCharts'
import { ConfirmDeleteDialog } from '@/components/domain/ConfirmDialog'
import { ClassificationBadge, DatasetStatusBadge } from '@/components/domain/StatusBadge'
import { PageError } from '@/components/domain/PageError'
import { PageBody, PageHeader } from '@/components/layout/AppShell'
import {
  Alert,
  Badge,
  Button,
  Code,
  Dialog,
  EmptyState,
  Field,
  LoadingPanel,
  Panel,
  PanelBody,
  PanelHeader,
  Select,
  Tabs,
  Textarea,
  toast,
} from '@/components/ui'
import { Column, DataTable, KeyValue, Pagination, usePagedRows } from '@/components/ui/table'
import { useDataset, useDatasetCard, useDatasetVersion, useDatasetVersions } from '@/hooks/queries'
import { ApiError, api } from '@/lib/api'
import { formatBytes, formatDateTime, formatNumber, formatPercent, shortId } from '@/lib/format'
import { useAuthStore } from '@/store/auth'
import type { Dataset, DatasetFile, DatasetVersion } from '@/lib/types'

/** Archive info exists in the API; the shared type does not have it yet. */
type DatasetWithArchive = Dataset & { archived_at?: string | null }

const CLASSIFICATIONS = ['public', 'internal', 'confidential', 'restricted'] as const
const FILE_ROLES = ['raw', 'train', 'validation', 'test', 'asset'] as const
const MUTABLE_STATUSES = new Set(['uploading', 'invalid'])

function errorMessage(exception: unknown, fallback: string): string {
  return exception instanceof ApiError ? exception.message : fallback
}

export default function DatasetDetailPage() {
  const { t } = useTranslation()
  const { datasetId } = useParams<{ datasetId: string }>()
  const navigate = useNavigate()
  const queryClient = useQueryClient()
  // `?tab=` deep link: "all versions" from the list, "datasheet" from the promote gate.
  const [searchParams] = useSearchParams()
  const [tab, setTab] = useState(() => {
    const requested = searchParams.get('tab') ?? ''
    return ['stats', 'files', 'versions', 'datasheet', 'card'].includes(requested)
      ? requested
      : 'overview'
  })
  const [selectedVersionId, setSelectedVersionId] = useState<string | null>(null)
  const [descriptionExpanded, setDescriptionExpanded] = useState(false)
  const [newVersionOpen, setNewVersionOpen] = useState(false)
  const [versionToDelete, setVersionToDelete] = useState<DatasetVersion | null>(null)
  const [fileToDelete, setFileToDelete] = useState<DatasetFile | null>(null)
  const [busy, setBusy] = useState(false)

  const { data: rawDataset, isLoading, error, refetch: refetchDataset } = useDataset(datasetId)
  const dataset = rawDataset as DatasetWithArchive | undefined
  // Permissions are in the dataset's project (RBAC). Editing needs `dataset:write`; deleting
  // the dataset or a ready version, and archiving, need `dataset:delete` (maintainer, owner).
  const canEditData = useAuthStore((state) => state.can('dataset:write', dataset?.project_id))
  const isAdmin = useAuthStore((state) => state.can('dataset:delete', dataset?.project_id))
  const canTrain = useAuthStore((state) => state.can('training:run', dataset?.project_id))
  const {
    data: versions,
    error: versionsError,
    refetch: refetchVersions,
  } = useDatasetVersions(datasetId)
  const activeVersionId = selectedVersionId ?? versions?.[0]?.id
  const {
    data: version,
    refetch,
    error: versionError,
  } = useDatasetVersion(activeVersionId, {
    refetchInterval: (query) =>
      (query.state.data?.status === 'validating' ? 3000 : false) as number | false,
  })
  const { data: card } = useDatasetCard(datasetId)
  // Hooks must be called BEFORE the early return (rules of React).
  const { paged: pagedErrors, pagination: errorPagination } = usePagedRows(
    version?.validation_errors_json ?? [],
    25,
  )

  if (error && !dataset)
    return <PageError error={error} onRetry={() => void refetchDataset()} className="m-6" asPage />
  if (isLoading || !dataset) return <LoadingPanel rows={6} className="m-6" />

  const archived = Boolean(dataset.archived_at)
  const canEdit = canEditData && !archived
  const versionMutable = Boolean(version && MUTABLE_STATUSES.has(version.status))
  const stats = version?.stats_json ?? {}
  const aggregate = stats.aggregate ?? {}
  const leakage = stats.leakage
  const splitCounts = stats.split?.counts ?? {}

  async function refreshAll() {
    await Promise.all([
      queryClient.invalidateQueries({ queryKey: ['dataset', datasetId] }),
      queryClient.invalidateQueries({ queryKey: ['dataset-version'] }),
      queryClient.invalidateQueries({ queryKey: ['datasets'] }),
    ])
  }

  async function deleteVersion(confirmName: string, reason: string) {
    if (!versionToDelete) return
    setBusy(true)
    try {
      const result = await api.post<{ freed_bytes: number }>(
        `/v1/dataset-versions/${versionToDelete.id}/delete`,
        { confirm_name: confirmName, reason: reason || null },
      )
      toast('ok', t('dataOps.versionDeleted', { size: formatBytes(result.freed_bytes) }))
      if (versionToDelete.id === activeVersionId) setSelectedVersionId(null)
      setVersionToDelete(null)
      await refreshAll()
    } catch (exception) {
      toast('danger', errorMessage(exception, t('errors.unknown')))
    } finally {
      setBusy(false)
    }
  }

  async function deleteFile(confirmName: string, reason: string) {
    if (!fileToDelete || !activeVersionId) return
    setBusy(true)
    try {
      await api.post(`/v1/dataset-versions/${activeVersionId}/files/${fileToDelete.id}/delete`, {
        confirm_name: confirmName,
        reason: reason || null,
      })
      toast('ok', t('dataOps.fileDeleted'))
      setFileToDelete(null)
      void refetch()
    } catch (exception) {
      toast('danger', errorMessage(exception, t('errors.unknown')))
    } finally {
      setBusy(false)
    }
  }

  const fileColumns: Column<DatasetFile>[] = [
    {
      key: 'name',
      header: t('datasets.files'),
      cell: (row) => <span className="font-mono text-xs">{row.filename}</span>,
    },
    {
      key: 'role',
      header: t('datasets.split'),
      cell: (row) => <Badge tone="outline">{row.role}</Badge>,
    },
    {
      key: 'rows',
      header: t('datasets.rowCount'),
      align: 'right',
      cell: (row) => formatNumber(row.row_count),
    },
    {
      key: 'size',
      header: t('datasets.size'),
      align: 'right',
      cell: (row) => formatBytes(row.size_bytes),
    },
    {
      key: 'hash',
      header: t('models.fileHash'),
      cell: (row) => <Code>{shortId(row.sha256, 12)}</Code>,
    },
    {
      key: 'download',
      header: '',
      align: 'right',
      cell: (row) => (
        <div className="flex justify-end gap-1">
          <Button
            size="sm"
            variant="ghost"
            aria-label={`${t('app.download')} ${row.filename}`}
            onClick={async () => {
              // If the signed URL cannot be fetched (permission denied, deleted
              // object) the reason is shown; the rejection used to go uncaught and
              // the button silently did nothing.
              try {
                const result = await api.get<{ url: string; expires_in: number }>(
                  `/v1/dataset-versions/${activeVersionId}/files/${row.id}/download-url`,
                )
                window.open(result.url, '_blank', 'noopener')
                toast(
                  'info',
                  t('datasets.downloadUrl'),
                  t('datasets.urlExpires', { seconds: result.expires_in }),
                )
              } catch (exception) {
                toast('danger', errorMessage(exception, t('errors.unknown')))
              }
            }}
          >
            <Download className="h-3.5 w-3.5" />
          </Button>
          {/* A faulty file can be removed from a version that is not ready; the manifest
              belongs to the platform. */}
          {canEdit && versionMutable && row.role !== 'manifest' && (
            <Button
              size="sm"
              variant="ghost"
              aria-label={`${t('dataOps.deleteFile')} ${row.filename}`}
              onClick={() => setFileToDelete(row)}
            >
              <Trash2 className="h-3.5 w-3.5 text-danger" />
            </Button>
          )}
        </div>
      ),
    },
  ]

  const versionColumns: Column<DatasetVersion>[] = [
    {
      key: 'version',
      header: t('datasets.version'),
      cell: (row) => (
        <button
          onClick={() => setSelectedVersionId(row.id)}
          className={row.id === activeVersionId ? 'font-mono text-signal' : 'font-mono text-ink'}
        >
          v{row.version_no}
        </button>
      ),
    },
    {
      key: 'status',
      header: t('infrastructure.status'),
      cell: (row) => <DatasetStatusBadge status={row.status} />,
    },
    {
      key: 'rows',
      header: t('datasets.rowCount'),
      align: 'right',
      cell: (row) => formatNumber(row.row_count),
    },
    {
      key: 'size',
      header: t('datasets.size'),
      align: 'right',
      cell: (row) => formatBytes(row.size_bytes),
    },
    {
      key: 'hash',
      header: t('datasets.contentHash'),
      cell: (row) => <Code>{shortId(row.content_hash, 12)}</Code>,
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
      cell: (row) => {
        // The only version is not deleted (the whole dataset is deleted instead); a ready
        // version needs `dataset:delete`.
        if (!canEditData || (versions?.length ?? 0) <= 1) return null
        const needsAdmin = row.status === 'ready' && !isAdmin
        return (
          <Button
            size="sm"
            variant="ghost"
            disabled={needsAdmin}
            title={needsAdmin ? t('dataOps.readyNeedsAdmin') : t('dataOps.deleteVersion')}
            aria-label={`${t('dataOps.deleteVersion')} v${row.version_no}`}
            onClick={() => setVersionToDelete(row)}
          >
            <Trash2 className="h-3.5 w-3.5 text-danger" />
          </Button>
        )
      },
    },
  ]

  return (
    <>
      {/* A long description bloated the header: it is not kept in the header; it is cut
          to two lines at the top of the body and expands with "devami" (R21). */}
      <PageHeader
        title={dataset.name}
        badge={
          <div className="flex items-center gap-1.5">
            <ClassificationBadge value={dataset.classification} />
            <Badge tone="outline">{t(`datasets.modalities.${dataset.modality}`)}</Badge>
            <Code>{dataset.dataset_format}</Code>
          </div>
        }
        actions={
          <>
            <Link to="/app/datasets">
              <Button size="sm" variant="ghost">
                <ArrowLeft className="h-3.5 w-3.5" />
                {t('app.back')}
              </Button>
            </Link>
            {canEdit && (
              <Button size="sm" variant="secondary" onClick={() => setNewVersionOpen(true)}>
                <Plus className="h-3.5 w-3.5" aria-hidden />
                {t('datasets.newVersion')}
              </Button>
            )}
            {/* Primary action: a user inspecting the dataset goes to training without going
                back to the menu; the form opens with a template that accepts this dataset. */}
            {canTrain && !archived && (
              <Link
                to={`/app/runs/new?dataset=${dataset.id}`}
                title={t('trainingForm.trainWithThisHint')}
              >
                <Button size="sm" variant="primary">
                  <Play className="h-3.5 w-3.5" aria-hidden />
                  {t('trainingForm.trainWithThis')}
                </Button>
              </Link>
            )}
            {canEdit && version?.status === 'invalid' && (
              <Button
                size="sm"
                variant="secondary"
                onClick={async () => {
                  try {
                    await api.post(`/v1/dataset-versions/${activeVersionId}/revalidate`)
                    toast('info', t('datasets.validationStarted'))
                    void refetch()
                  } catch (exception) {
                    toast('danger', errorMessage(exception, t('errors.unknown')))
                  }
                }}
              >
                <RefreshCw className="h-3.5 w-3.5" />
                {t('datasets.revalidate')}
              </Button>
            )}
          </>
        }
      />
      <PageBody className="space-y-4">
        {/* If the version list or details cannot be fetched, the reason and "tekrar dene";
            the tabs used to stay silently empty. */}
        {((versionsError && !versions) || (versionError && !version)) && (
          <PageError
            error={versionsError ?? versionError}
            onRetry={() => void (versionsError ? refetchVersions() : refetch())}
          />
        )}
        {archived && (
          <Alert tone="warn" title={t('dataOps.archived')}>
            {t('dataOps.archivedBanner', { date: formatDateTime(dataset.archived_at ?? null) })}
          </Alert>
        )}
        {dataset.description && (
          <div className="max-w-3xl">
            <p id="dataset-description" className={cnDescription(descriptionExpanded)}>
              {dataset.description}
            </p>
            {dataset.description.length > 160 && (
              <button
                type="button"
                aria-expanded={descriptionExpanded}
                aria-controls="dataset-description"
                onClick={() => setDescriptionExpanded((previous) => !previous)}
                className="mt-0.5 text-2xs text-signal underline-offset-2 hover:underline"
              >
                {descriptionExpanded ? t('app.showLess') : t('app.showMore')}
              </button>
            )}
          </div>
        )}
        <Tabs
          active={tab}
          onChange={setTab}
          tabs={[
            { key: 'overview', label: t('app.details') },
            { key: 'stats', label: t('datasets.stats') },
            { key: 'files', label: t('datasets.files') },
            { key: 'versions', label: t('datasets.versions') },
            { key: 'datasheet', label: t('datasheet.tab') },
            { key: 'card', label: t('datasets.card') },
          ]}
        />

        {version?.status === 'validating' && (
          <Alert tone="info" title={t('datasets.validating')}>
            {t('app.loading')}
          </Alert>
        )}

        {version?.status === 'invalid' && (
          <Panel>
            <PanelHeader
              title={t('datasets.validationErrors')}
              description={`${version.validation_errors_json.length} ${t('datasets.errorLine').toLowerCase()}`}
            />
            <DataTable
              dense
              columns={[
                { key: 'file', header: t('datasets.files'), cell: (row) => row.file ?? '—' },
                {
                  key: 'line',
                  header: t('datasets.errorLine'),
                  align: 'right',
                  cell: (row) => row.line,
                },
                {
                  key: 'code',
                  header: t('datasets.errorCode'),
                  cell: (row) => <Code>{row.code}</Code>,
                },
                { key: 'message', header: t('datasets.errorMessage'), cell: (row) => row.message },
              ]}
              rows={pagedErrors}
              rowKey={(row) => `${row.file}-${row.line}-${row.code}`}
            />
            {/* Previously the first 100 rows were shown and the rest were SILENTLY dropped;
                now all errors can be seen, paginated. */}
            <Pagination {...errorPagination} />
          </Panel>
        )}

        {leakage && leakage.pair_count > 0 && (
          <Alert tone="warn" title={t('datasets.leakageFound', { count: leakage.pair_count })}>
            <p>{t('datasets.leakageWarning')}</p>
            <ul className="mt-2 space-y-1 font-mono text-2xs">
              {leakage.pairs.slice(0, 5).map((pair, index) => (
                <li key={index} className="truncate">
                  [{pair.eval_split}] {formatPercent(pair.similarity, 1)} · {pair.preview}
                </li>
              ))}
            </ul>
          </Alert>
        )}

        {tab === 'overview' && version && (
          <div className="grid gap-4 lg:grid-cols-2">
            <Panel>
              <PanelHeader title={t('app.details')} />
              <PanelBody>
                <KeyValue
                  items={[
                    { label: t('datasets.version'), value: `v${version.version_no}` },
                    {
                      label: t('infrastructure.status'),
                      value: <DatasetStatusBadge status={version.status} />,
                    },
                    { label: t('datasets.rowCount'), value: formatNumber(version.row_count) },
                    { label: t('datasets.size'), value: formatBytes(version.size_bytes) },
                    {
                      label: t('datasets.contentHash'),
                      value: <Code>{shortId(version.content_hash, 16)}</Code>,
                    },
                    {
                      label: t('datasets.splitHash'),
                      value: <Code>{shortId(version.split_hash, 16)}</Code>,
                    },
                    { label: t('datasets.license'), value: dataset.license ?? '—' },
                    {
                      label: t('datasets.deidentified'),
                      value:
                        dataset.deidentified === null
                          ? '—'
                          : dataset.deidentified
                            ? t('app.yes')
                            : t('app.no'),
                    },
                  ]}
                />
                {dataset.retention_note && (
                  <p className="mt-4 rounded-panel border border-line bg-surface-sunken p-3 text-xs text-ink-muted">
                    {dataset.retention_note}
                  </p>
                )}
              </PanelBody>
            </Panel>

            <Panel>
              <PanelHeader
                title={t('datasets.split')}
                description={`${t('datasets.seed')}: ${String(
                  (stats.split?.config as Record<string, unknown> | undefined)?.seed ?? '—',
                )}`}
              />
              <PanelBody className="space-y-4">
                {Object.keys(splitCounts).length > 0 ? (
                  <DistributionBar distribution={splitCounts} />
                ) : (
                  <p className="text-xs text-ink-faint">{t('app.empty')}</p>
                )}
                {leakage && leakage.pair_count === 0 && (
                  <Alert tone="ok">{t('datasets.leakageNone')}</Alert>
                )}
                {stats.duplicates && (
                  <p className="text-2xs text-ink-faint">
                    {t('datasets.duplicates')}:{' '}
                    {formatNumber(stats.duplicates.exact_duplicate_count)}
                  </p>
                )}
              </PanelBody>
            </Panel>

            {(canEditData || isAdmin) && (
              <ManagePanel
                dataset={dataset}
                canEdit={canEditData}
                isAdmin={isAdmin}
                archived={archived}
                onChanged={refreshAll}
                onDeleted={async () => {
                  await queryClient.invalidateQueries({ queryKey: ['datasets'] })
                  navigate('/app/datasets')
                }}
              />
            )}
          </div>
        )}

        {tab === 'stats' && (
          <div className="grid gap-4 lg:grid-cols-2">
            {aggregate.label_distribution && (
              <Panel>
                <PanelHeader title={t('datasets.labelDistribution')} />
                <PanelBody>
                  <DistributionBar distribution={aggregate.label_distribution} />
                </PanelBody>
              </Panel>
            )}
            {aggregate.char_length?.histogram && (
              <Panel>
                <PanelHeader
                  title={t('datasets.lengthStats')}
                  description={`p50 ${formatNumber(aggregate.char_length.p50)} · p95 ${formatNumber(
                    aggregate.char_length.p95,
                  )}`}
                />
                <PanelBody>
                  <HistogramChart data={aggregate.char_length.histogram} />
                </PanelBody>
              </Panel>
            )}
            {aggregate.duration_seconds_histogram && (
              <Panel>
                <PanelHeader title={t('datasets.lengthStats')} />
                <PanelBody>
                  <HistogramChart data={aggregate.duration_seconds_histogram} />
                </PanelBody>
              </Panel>
            )}
            {(stats.warnings?.length ?? 0) > 0 && (
              <Panel className="lg:col-span-2">
                <PanelHeader title={t('datasets.warningsTitle')} />
                <PanelBody className="space-y-2">
                  {stats.warnings?.map((warning, index) => (
                    <Alert key={index} tone="warn" title={warning.code}>
                      {warning.message}
                    </Alert>
                  ))}
                </PanelBody>
              </Panel>
            )}
            {!aggregate.label_distribution && !aggregate.char_length && (
              <Panel className="lg:col-span-2">
                <EmptyState
                  icon={AlertTriangle}
                  title={t('app.empty')}
                  description={t('datasets.validating')}
                />
              </Panel>
            )}
          </div>
        )}

        {tab === 'files' && version && (
          <div className="space-y-4">
            {canEdit && versionMutable && activeVersionId && (
              <UploadPanel
                versionId={activeVersionId}
                versionNo={version.version_no}
                hasFiles={version.files.length > 0}
                onChanged={() => void refetch()}
              />
            )}
            {canEdit && !versionMutable && version.status === 'ready' && (
              <Alert tone="info">{t('dataOps.readOnlyVersion')}</Alert>
            )}
            <Panel>
              <DataTable
                columns={fileColumns}
                rows={version.files}
                rowKey={(row) => row.id}
                empty={<EmptyState icon={FileText} title={t('app.empty')} />}
              />
            </Panel>
          </div>
        )}

        {tab === 'versions' && (
          <Panel>
            <DataTable
              columns={versionColumns}
              rows={versions ?? []}
              rowKey={(row) => row.id}
              selectedKeys={new Set(activeVersionId ? [activeVersionId] : [])}
              empty={<EmptyState title={t('app.empty')} />}
            />
          </Panel>
        )}

        {tab === 'datasheet' && datasetId && <DatasheetTab datasetId={datasetId} />}

        {tab === 'card' && datasetId && (
          <MarkdownCardPanel
            title={t('datasets.card')}
            generated={card?.generated_markdown ?? ''}
            edited={card?.edited_markdown ?? null}
            canEdit={canEdit}
            onSave={async (markdown) => {
              await api.put(`/v1/datasets/${datasetId}/card`, { edited_markdown: markdown })
              await queryClient.invalidateQueries({ queryKey: ['dataset', datasetId, 'card'] })
            }}
          />
        )}
      </PageBody>

      {datasetId && (
        <NewVersionDialog
          open={newVersionOpen}
          datasetId={datasetId}
          onClose={() => setNewVersionOpen(false)}
          onCreated={async (created) => {
            setNewVersionOpen(false)
            setSelectedVersionId(created.id)
            setTab('files')
            await refreshAll()
          }}
        />
      )}

      <ConfirmDeleteDialog
        open={versionToDelete !== null}
        onClose={() => setVersionToDelete(null)}
        onConfirm={(confirmName, reason) => void deleteVersion(confirmName, reason)}
        title={t('dataOps.deleteVersionTitle', { no: versionToDelete?.version_no ?? '' })}
        description={t('dataOps.deleteVersionBody')}
        expectedName={versionToDelete ? `${dataset.name} v${versionToDelete.version_no}` : ''}
        loading={busy}
      />
      <ConfirmDeleteDialog
        open={fileToDelete !== null}
        onClose={() => setFileToDelete(null)}
        onConfirm={(confirmName, reason) => void deleteFile(confirmName, reason)}
        title={t('dataOps.deleteFileTitle', { name: fileToDelete?.filename ?? '' })}
        description={t('dataOps.deleteFileBody')}
        expectedName={fileToDelete?.filename ?? ''}
        loading={busy}
      />
    </>
  )
}

function cnDescription(expanded: boolean): string {
  return expanded
    ? 'text-xs leading-relaxed text-ink-muted'
    : 'line-clamp-2 text-xs leading-relaxed text-ink-muted'
}

/** New (empty) version: its files are uploaded from the Files tab. */
function NewVersionDialog({
  open,
  datasetId,
  onClose,
  onCreated,
}: {
  open: boolean
  datasetId: string
  onClose: () => void
  onCreated: (version: DatasetVersion) => void | Promise<void>
}) {
  const { t } = useTranslation()
  const [notes, setNotes] = useState('')
  const [busy, setBusy] = useState(false)

  async function submit() {
    setBusy(true)
    try {
      const created = await api.post<DatasetVersion>(`/v1/datasets/${datasetId}/versions`, {
        notes: notes.trim() || null,
      })
      toast('ok', t('dataOps.versionCreated', { no: created.version_no }))
      setNotes('')
      await onCreated(created)
    } catch (exception) {
      toast('danger', errorMessage(exception, t('errors.unknown')))
    } finally {
      setBusy(false)
    }
  }

  return (
    <Dialog
      open={open}
      onClose={onClose}
      title={t('dataOps.newVersionTitle')}
      description={t('dataOps.newVersionBody')}
      footer={
        <>
          <Button variant="ghost" onClick={onClose}>
            {t('app.cancel')}
          </Button>
          <Button variant="primary" loading={busy} onClick={() => void submit()}>
            {t('datasets.newVersion')}
          </Button>
        </>
      }
    >
      <Field label={t('dataOps.notes')}>
        <Textarea
          value={notes}
          onChange={(event) => setNotes(event.target.value)}
          placeholder={t('dataOps.notesPlaceholder')}
          rows={3}
          maxLength={4000}
        />
      </Field>
    </Dialog>
  )
}

/** Uploading files to a version that is not ready, and starting validation. */
function UploadPanel({
  versionId,
  versionNo,
  hasFiles,
  onChanged,
}: {
  versionId: string
  versionNo: number
  hasFiles: boolean
  onChanged: () => void
}) {
  const { t } = useTranslation()
  const inputRef = useRef<HTMLInputElement>(null)
  const [role, setRole] = useState<(typeof FILE_ROLES)[number]>('raw')
  const [busy, setBusy] = useState(false)

  async function upload(files: FileList | null) {
    if (!files || files.length === 0) return
    setBusy(true)
    try {
      for (const file of Array.from(files)) {
        const formData = new FormData()
        formData.append('file', file)
        formData.append('role', role)
        await api.upload<DatasetFile>(`/v1/dataset-versions/${versionId}/files`, formData)
        toast('ok', t('dataOps.uploadedFile', { name: file.name }))
      }
      onChanged()
    } catch (exception) {
      toast('danger', errorMessage(exception, t('errors.unknown')))
    } finally {
      setBusy(false)
      if (inputRef.current) inputRef.current.value = ''
    }
  }

  async function validate() {
    setBusy(true)
    try {
      await api.post(`/v1/dataset-versions/${versionId}/validate`, {})
      toast('info', t('datasets.validationStarted'))
      onChanged()
    } catch (exception) {
      toast('danger', errorMessage(exception, t('errors.unknown')))
    } finally {
      setBusy(false)
    }
  }

  return (
    <Panel>
      <PanelHeader
        title={t('dataOps.uploadTitle', { no: versionNo })}
        description={t('dataOps.uploadHint')}
      />
      <PanelBody className="flex flex-wrap items-end gap-3">
        <Field label={t('dataOps.role')} className="w-full sm:w-56">
          <Select
            value={role}
            onChange={(event) => setRole(event.target.value as (typeof FILE_ROLES)[number])}
          >
            {FILE_ROLES.map((item) => (
              <option key={item} value={item}>
                {t(`dataOps.roles.${item}`)}
              </option>
            ))}
          </Select>
        </Field>
        <input
          ref={inputRef}
          type="file"
          multiple
          accept={role === 'asset' ? undefined : '.jsonl,.json'}
          className="sr-only"
          aria-label={t('dataOps.chooseFile')}
          onChange={(event) => void upload(event.target.files)}
        />
        <Button variant="secondary" loading={busy} onClick={() => inputRef.current?.click()}>
          <Upload className="h-3.5 w-3.5" aria-hidden />
          {t('datasets.upload')}
        </Button>
        <Button
          variant="primary"
          disabled={!hasFiles || busy}
          onClick={() => void validate()}
          className="sm:ml-auto"
        >
          {t('datasets.validate')}
        </Button>
      </PanelBody>
    </Panel>
  )
}

/** Privacy class, archiving and permanent deletion. */
function ManagePanel({
  dataset,
  canEdit,
  isAdmin,
  archived,
  onChanged,
  onDeleted,
}: {
  dataset: DatasetWithArchive
  /** Changing the privacy class needs `dataset:write`. */
  canEdit: boolean
  isAdmin: boolean
  archived: boolean
  onChanged: () => Promise<void>
  onDeleted: () => Promise<void>
}) {
  const { t } = useTranslation()
  const [classification, setClassification] = useState<string>(dataset.classification)
  const [confirm, setConfirm] = useState<'archive' | 'delete' | null>(null)
  const [busy, setBusy] = useState(false)

  async function saveClassification() {
    setBusy(true)
    try {
      await api.patch(`/v1/datasets/${dataset.id}`, { classification })
      toast('ok', t('dataOps.classificationSaved'))
      await onChanged()
    } catch (exception) {
      toast('danger', errorMessage(exception, t('errors.unknown')))
    } finally {
      setBusy(false)
    }
  }

  async function confirmAction(confirmName: string, reason: string) {
    const action = confirm
    if (!action) return
    setBusy(true)
    try {
      if (action === 'archive') {
        await api.post(`/v1/datasets/${dataset.id}/archive`, {
          confirm_name: confirmName,
          reason: reason || null,
        })
        toast('ok', t('dataOps.archived'))
        setConfirm(null)
        await onChanged()
      } else {
        const result = await api.post<{ freed_bytes: number }>(
          `/v1/datasets/${dataset.id}/delete`,
          { confirm_name: confirmName, reason: reason || null },
        )
        toast('ok', t('dataOps.datasetDeleted', { size: formatBytes(result.freed_bytes) }))
        setConfirm(null)
        await onDeleted()
      }
    } catch (exception) {
      toast('danger', errorMessage(exception, t('errors.unknown')))
    } finally {
      setBusy(false)
    }
  }

  return (
    <Panel className="lg:col-span-2">
      <PanelHeader title={t('dataOps.manage')} description={t('dataOps.manageHint')} />
      <PanelBody className="flex flex-wrap items-end gap-3">
        <Field
          label={t('datasets.classification')}
          hint={t('datasets.classificationHint')}
          className="w-full sm:w-72"
        >
          <Select
            value={classification}
            disabled={archived || !canEdit}
            onChange={(event) => setClassification(event.target.value)}
          >
            {CLASSIFICATIONS.map((item) => (
              <option key={item} value={item}>
                {t(`datasets.classifications.${item}`)}
              </option>
            ))}
          </Select>
        </Field>
        <Button
          variant="secondary"
          disabled={!canEdit || archived || busy || classification === dataset.classification}
          onClick={() => void saveClassification()}
        >
          <Pencil className="h-3.5 w-3.5" aria-hidden />
          {t('dataOps.classificationSave')}
        </Button>
        {isAdmin && (
          <div className="flex flex-wrap gap-2 sm:ml-auto">
            {!archived && (
              <Button variant="secondary" onClick={() => setConfirm('archive')}>
                <Archive className="h-3.5 w-3.5" aria-hidden />
                {t('dataOps.archive')}
              </Button>
            )}
            <Button variant="danger" onClick={() => setConfirm('delete')}>
              <Trash2 className="h-3.5 w-3.5" aria-hidden />
              {t('dataOps.deleteDataset')}
            </Button>
          </div>
        )}
      </PanelBody>
      <ConfirmDeleteDialog
        open={confirm !== null}
        onClose={() => setConfirm(null)}
        onConfirm={(confirmName, reason) => void confirmAction(confirmName, reason)}
        title={confirm === 'archive' ? t('dataOps.archiveTitle') : t('dataOps.deleteDatasetTitle')}
        description={
          confirm === 'archive' ? t('dataOps.archiveBody') : t('dataOps.deleteDatasetBody')
        }
        expectedName={dataset.name}
        loading={busy}
      />
    </Panel>
  )
}

/** Dataset card: the auto-generated text can be edited by hand (the edit is kept). */
