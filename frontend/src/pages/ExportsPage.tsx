import {
  Download,
  ExternalLink,
  FolderOpen,
  Link2,
  PackageOpen,
  Plus,
  Trash2,
  UploadCloud,
  X,
  XCircle,
} from 'lucide-react'
import { useEffect, useRef, useState } from 'react'
import { useTranslation } from 'react-i18next'
import { Link, useSearchParams } from 'react-router-dom'
import { BaseModelGgufDialog } from '@/components/domain/BaseModelGgufDialog'
import { ConfirmDeleteDialog } from '@/components/domain/ConfirmDialog'
import { ExportUsage } from '@/components/domain/ExportUsage'
import { FailureOutput } from '@/components/domain/FailureDetails'
import { GgufQualityTable } from '@/components/domain/GgufQualityTable'
import { PublishGgufDialog } from '@/components/domain/PublishGgufDialog'
import { ExportStatusBadge } from '@/components/domain/StatusBadge'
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
  toast,
} from '@/components/ui'
import { Column, DataTable, KeyValue, Pagination } from '@/components/ui/table'
import { useExportJob, useExports } from '@/hooks/queries'
import { ApiError, api } from '@/lib/api'
import { copyText } from '@/lib/clipboard'
import { formatBytes, formatDateTime, formatDuration, shortId } from '@/lib/format'
import { failureSummary } from '@/lib/serverText'
import { useAuthStore } from '@/store/auth'
import { useUiStore } from '@/store/ui'
import type { ExportJob } from '@/lib/types'

const ACTIVE = new Set(['queued', 'preparing', 'running'])

/**
 * Sureli indirme baglantisini alir ve acar. Indirme ucu erisimi denetime
 * yazar; baglanti kisa omurludur, bu yuzden tiklaninca istenir. Taban
 * modelden (egitimsiz) export'un versiyonu yoktur: dosya export ucundan istenir.
 */
async function openDownload(
  job: Pick<ExportJob, 'id' | 'model_version_id'>,
  path: string,
  bucket: string,
) {
  const result = job.model_version_id
    ? await api.get<{ url: string; curl: string }>(
        `/v1/model-versions/${job.model_version_id}/download-url`,
        { path, bucket },
      )
    : await api.get<{ url: string; curl: string }>(`/v1/exports/${job.id}/download-url`, {
        path,
      })
  window.open(result.url, '_blank', 'noopener')
  return result
}

function versionLabel(row: ExportJob | null, fallback: string): string {
  if (row?.model_name && row.version_no) return `${row.model_name} v${row.version_no}`
  return row?.model_name ?? fallback
}

/** Kaynak kimligi: versiyon ya da (egitimsiz export'ta) taban model. */
function sourceId(job: Pick<ExportJob, 'model_version_id' | 'base_model_id'>): string {
  return shortId(job.model_version_id ?? job.base_model_id ?? '', 8)
}

/** Ayrintinin paylasilabilir adresi: `?export=<id>` satiri acar. */
function exportLink(id: string): string {
  return `${window.location.origin}/app/exports?export=${id}`
}

/** Onay metni sunucuyla ayni kural: hedef + kimligin ilk 8 karakteri. */
function exportConfirmationName(exportJob: Pick<ExportJob, 'id' | 'target'>): string {
  return `${exportJob.target}-${exportJob.id.slice(0, 8)}`
}

/** Disari yayin (Hugging Face) kaydi: nesne deposunda karsiligi yoktur. */
const EXTERNAL_BUCKET = 'external'

/**
 * Disa aktarim ayrintisi. Adresle acilir (`?export=<id>`): baglanti
 * paylasilabilir, sayfa yenilenince ayni ayrinti acik kalir ve satir
 * gorunen sayfada olmasa da (eski kayit) ayrinti yuklenir. Acildiginda
 * gorunur alana kaydirilir; eskiden tablonun altinda acilip fark
 * edilmiyordu.
 */
function ExportDetail({
  exportId,
  row,
  canDelete,
  canPublish,
  onDeleted,
  onClose,
}: {
  exportId: string
  /** Listedeki satir (model adi, surum); gorunen sayfada yoksa null. */
  row: ExportJob | null
  /** `export:delete` (bakimci, sahip, yonetici). */
  canDelete: boolean
  /** `export:publish`: taban modelden uretilen GGUF serisinin Hub'a yayini. */
  canPublish: boolean
  onDeleted: () => void
  onClose: () => void
}) {
  const { t } = useTranslation()
  const [confirmOpen, setConfirmOpen] = useState(false)
  const [publishOpen, setPublishOpen] = useState(false)
  const [busy, setBusy] = useState(false)
  const headingRef = useRef<HTMLDivElement>(null)
  const { data, error, refetch } = useExportJob(exportId, {
    // Yalnizca devam eden is yoklanir; biten isin ayrintisi degismez.
    refetchInterval: (query) => (ACTIVE.has(query.state.data?.status ?? '') ? 6000 : false),
  })
  const loaded = Boolean(data)

  useEffect(() => {
    if (!loaded) return
    const node = headingRef.current
    node?.scrollIntoView?.({ block: 'start', behavior: 'smooth' })
    node?.focus({ preventScroll: true })
  }, [exportId, loaded])

  if (error && !data) return <PageError error={error} onRetry={() => void refetch()} />
  if (!data) return <LoadingPanel rows={3} />

  // Calisan is once iptal edilir; Hub yayininin kaydi korunur (sunucu da reddeder).
  const hubRecord = data.target === 'huggingface-hub' && data.status === 'completed'
  const deletable = canDelete && !ACTIVE.has(data.status) && !hubRecord
  const publishable =
    canPublish &&
    Boolean(data.base_model_id) &&
    data.target === 'gguf' &&
    data.status === 'completed'

  async function copyLink() {
    if (await copyText(exportLink(exportId))) toast('ok', t('exports.linkCopied'))
    else toast('warn', t('app.copyFailed'))
  }

  async function remove(confirmName: string, reason: string) {
    setBusy(true)
    try {
      const result = await api.post<{ freed_bytes: number }>(`/v1/exports/${exportId}/delete`, {
        confirm_name: confirmName,
        reason: reason || null,
      })
      toast('ok', t('dataOps.exportDeleted', { size: formatBytes(result.freed_bytes) }))
      setConfirmOpen(false)
      onDeleted()
    } catch (exception) {
      toast('danger', exception instanceof ApiError ? exception.message : t('errors.unknown'))
    } finally {
      setBusy(false)
    }
  }

  const title = `${t(`exports.targets.${data.target}` as never)} · ${versionLabel(
    row,
    sourceId(data),
  )}`

  return (
    <section
      className="scroll-mt-4 space-y-4"
      aria-label={`${t('exports.detailOf')}: ${title}`}
      data-testid="export-detail"
    >
      <Panel>
        <div ref={headingRef} tabIndex={-1} className="focus:outline-hidden">
          <PanelHeader
            title={title}
            actions={
              <div className="flex flex-wrap items-center gap-2">
                <ExportStatusBadge status={data.status} />
                {publishable && (
                  <Button size="sm" variant="secondary" onClick={() => setPublishOpen(true)}>
                    <UploadCloud className="h-3.5 w-3.5" aria-hidden />
                    {t('exports.publishGguf.button')}
                  </Button>
                )}
                <Button size="sm" variant="ghost" onClick={() => void copyLink()}>
                  <Link2 className="h-3.5 w-3.5" aria-hidden />
                  {t('exports.copyLink')}
                </Button>
                {deletable && (
                  <Button size="sm" variant="ghost" onClick={() => setConfirmOpen(true)}>
                    <Trash2 className="h-3.5 w-3.5 text-danger" aria-hidden />
                    {t('dataOps.exportDelete')}
                  </Button>
                )}
                <Button
                  size="icon"
                  variant="ghost"
                  aria-label={t('exports.closeDetail')}
                  title={t('exports.closeDetail')}
                  onClick={onClose}
                >
                  <X className="h-4 w-4" aria-hidden />
                </Button>
              </div>
            }
          />
        </div>
        <PanelBody className="space-y-4">
          {data.status === 'running' && <Progress value={data.progress_percent} showLabel />}
          {/* Ozet (hata kodundan, arayuz dilinde) baslikta; ham cikti ayri blokta.
              Konteyner logunun sonu asagida ayrica gosterilir. */}
          {(data.failure || data.error_message) && (
            <Alert tone="danger" title={failureSummary(data.failure, data.error_message)}>
              {data.failure?.output && <FailureOutput failure={data.failure} />}
            </Alert>
          )}
          {canDelete && hubRecord && <Alert tone="info">{t('dataOps.hubRecordProtected')}</Alert>}
          <KeyValue
            items={[
              ...(data.base_model_id
                ? [{ label: t('exports.source'), value: t('exports.sourceBaseModel') }]
                : []),
              { label: t('exports.duration'), value: formatDuration(data.duration_seconds) },
              { label: t('exports.baseLicense'), value: data.base_model_license ?? '—' },
              { label: t('audit.timestamp'), value: formatDateTime(data.created_at) },
              {
                label: t('exports.requiresGpu'),
                value: data.requires_gpu ? t('app.yes') : t('app.no'),
              },
            ]}
          />
          {Object.keys(data.tool_versions_json).length > 0 && (
            <div>
              <p className="label-caps mb-1.5">{t('exports.toolVersions')}</p>
              <div className="flex flex-wrap gap-1.5">
                {Object.entries(data.tool_versions_json).map(([key, value]) => (
                  <Badge key={key} tone="outline">
                    {key} {String(value).slice(0, 14)}
                  </Badge>
                ))}
              </div>
            </div>
          )}
        </PanelBody>
      </Panel>

      {Object.keys(data.quality_json?.quantizations ?? {}).length > 0 && data.quality_json && (
        <GgufQualityTable quality={data.quality_json} />
      )}

      {data.status === 'completed' && (
        <ExportUsage
          target={data.target}
          files={data.artifacts.map((artifact) => artifact.name)}
          modelName={row?.model_name}
          versionNo={row?.version_no}
        />
      )}

      <Panel>
        <PanelHeader title={t('exports.artifacts')} />
        <DataTable
          columns={[
            {
              key: 'name',
              header: t('models.filePath'),
              primary: true,
              cell: (row) => <span className="font-mono text-2xs">{row.name}</span>,
            },
            {
              key: 'size',
              header: t('models.fileSize'),
              align: 'right',
              cell: (row) => formatBytes(row.size_bytes),
            },
            {
              key: 'hash',
              header: t('models.fileHash'),
              hideOnMobile: true,
              cell: (row) => <Code>{shortId(row.sha256, 12)}</Code>,
            },
            {
              key: 'download',
              header: '',
              align: 'right',
              cell: (row) =>
                row.bucket === EXTERNAL_BUCKET ? (
                  // Hub yayini: indirilecek nesne yok; yayinin adresi acilir.
                  <a
                    href={row.path}
                    target="_blank"
                    rel="noopener noreferrer"
                    className="inline-flex items-center gap-1 text-xs text-signal hover:underline"
                  >
                    <ExternalLink className="h-3.5 w-3.5" aria-hidden />
                    {t('dataOps.openExternal')}
                  </a>
                ) : (
                  <Button
                    size="sm"
                    variant="ghost"
                    onClick={async () => {
                      const result = await openDownload(data, row.path, row.bucket)
                      if (await copyText(result.curl)) {
                        toast('ok', t('app.copied'), t('models.downloadCommand'))
                      }
                    }}
                  >
                    {t('app.download')}
                  </Button>
                ),
            },
          ]}
          rows={data.artifacts}
          rowKey={(row) => row.path}
          empty={<EmptyState title={t('app.empty')} />}
        />
      </Panel>

      {data.log_tail && (
        <Panel>
          <PanelHeader title={t('exports.logTail')} />
          <PanelBody>
            <pre className="max-h-64 overflow-auto whitespace-pre-wrap font-mono text-2xs text-ink-muted">
              {data.log_tail}
            </pre>
          </PanelBody>
        </Panel>
      )}

      {publishable && (
        <PublishGgufDialog open={publishOpen} onClose={() => setPublishOpen(false)} source={data} />
      )}

      <ConfirmDeleteDialog
        open={confirmOpen}
        onClose={() => setConfirmOpen(false)}
        onConfirm={(confirmName, reason) => void remove(confirmName, reason)}
        title={t('dataOps.exportDelete')}
        description={t('dataOps.exportDeleteBody')}
        expectedName={exportConfirmationName(data)}
        loading={busy}
      />
    </section>
  )
}

export default function ExportsPage() {
  const { t } = useTranslation()
  const projectId = useUiStore((state) => state.activeProjectId)
  // Iptal `export:run` (katkici ve ustu), silme `export:delete` (bakimci, sahip).
  const canCancel = useAuthStore((state) => state.can('export:run', projectId))
  const canDelete = useAuthStore((state) => state.can('export:delete', projectId))
  const canPublish = useAuthStore((state) => state.can('export:publish', projectId))
  const [offset, setOffset] = useState(0)
  const [baseGgufOpen, setBaseGgufOpen] = useState(false)
  // Secili satir adreste tutulur (`?export=<id>`): derin baglanti ve yenileme.
  const [searchParams, setSearchParams] = useSearchParams()
  const selected = searchParams.get('export')
  const setSelected = (id: string | null) =>
    setSearchParams(
      (params) => {
        if (id) params.set('export', id)
        else params.delete('export')
        return params
      },
      { replace: true },
    )
  const limit = 25

  const { data, isLoading, error, refetch } = useExports(
    { project_id: projectId ?? undefined, limit, offset },
    {
      // Devam eden disa aktarim varken sik, yokken seyrek yoklanir.
      refetchInterval: (query) =>
        query.state.data?.items.some((item) => ACTIVE.has(item.status)) ? 8000 : 60_000,
    },
  )

  const columns: Column<ExportJob>[] = [
    {
      // Hash yerine "model adi vN": hangi modelin disa aktarimi oldugu
      // UUID'den anlasilmiyordu.
      key: 'model',
      header: t('insights.exports.version'),
      primary: true,
      cell: (row) =>
        row.model_version_id ? (
          <Link
            to={`/app/models/versions/${row.model_version_id}`}
            onClick={(event) => event.stopPropagation()}
            className="font-medium text-ink hover:text-signal"
          >
            {versionLabel(row, sourceId(row))}
          </Link>
        ) : (
          // Taban modelden (egitimsiz) export: versiyon sayfasi yok.
          <span className="flex items-center gap-2">
            <span className="font-medium text-ink">{versionLabel(row, sourceId(row))}</span>
            <Badge tone="outline">{t('exports.sourceBaseModel')}</Badge>
          </span>
        ),
    },
    {
      key: 'target',
      header: t('exports.target'),
      cell: (row) => (
        <span className="flex items-center gap-2">
          <span className="text-ink-muted">{t(`exports.targets.${row.target}` as never)}</span>
          {row.requires_gpu && <Badge tone="warn">GPU</Badge>}
        </span>
      ),
    },
    {
      key: 'status',
      header: t('infrastructure.status'),
      cell: (row) => (
        <div className="space-y-0.5">
          <ExportStatusBadge status={row.status} />
          {/* Basarisizlik nedeni satirda gorunur (eskiden yalnizca ayrintida). */}
          {row.status === 'failed' && (row.failure || row.error_message) && (
            <span
              className="block max-w-[18rem] truncate text-2xs text-danger"
              title={failureSummary(row.failure, row.error_message)}
            >
              {failureSummary(row.failure, row.error_message)}
            </span>
          )}
        </div>
      ),
    },
    {
      key: 'size',
      header: t('insights.exports.size'),
      align: 'right',
      hideOnMobile: true,
      cell: (row) => (
        <span className="whitespace-nowrap font-mono text-2xs">
          {row.artifact_count ? formatBytes(row.total_size_bytes ?? 0) : '—'}
        </span>
      ),
    },
    {
      key: 'duration',
      header: t('exports.duration'),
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
        <span className="whitespace-nowrap text-2xs">{formatDateTime(row.created_at)}</span>
      ),
    },
    {
      key: 'actions',
      header: '',
      align: 'right',
      cell: (row) => {
        if (canCancel && ACTIVE.has(row.status)) {
          return (
            <Button
              size="sm"
              variant="ghost"
              aria-label={t('app.cancel')}
              onClick={async (event) => {
                event.stopPropagation()
                await api.post(`/v1/exports/${row.id}/cancel`)
                toast('info', t('exports.cancelled'))
                void refetch()
              }}
            >
              <XCircle className="h-3.5 w-3.5" />
            </Button>
          )
        }
        if (row.status !== 'completed') return null
        if (row.download) {
          const file = row.download
          return (
            <Button
              size="sm"
              variant="ghost"
              aria-label={t('insights.exports.downloadFile', { name: file.name })}
              title={`${file.name} · ${formatBytes(file.size_bytes)}`}
              onClick={async (event) => {
                event.stopPropagation()
                try {
                  await openDownload(row, file.path, file.bucket)
                } catch (exception) {
                  toast(
                    'danger',
                    exception instanceof ApiError ? exception.message : t('errors.unknown'),
                  )
                }
              }}
            >
              <Download className="h-3.5 w-3.5" />
              <span className="hidden xl:inline">{t('insights.exports.download')}</span>
            </Button>
          )
        }
        if (row.directory_artifacts) {
          // Klasor ciktilari (adapter, birlestirilmis model) tek dosya
          // olarak indirilemez; ayrinti dosya listesini acar.
          return (
            <Button
              size="sm"
              variant="ghost"
              aria-label={t('insights.exports.folderOutput')}
              title={t('insights.exports.folderOutput')}
              onClick={(event) => {
                event.stopPropagation()
                setSelected(row.id)
              }}
            >
              <FolderOpen className="h-3.5 w-3.5" />
            </Button>
          )
        }
        return null
      },
    },
  ]

  const selectedRow = data?.items.find((item) => item.id === selected) ?? null

  return (
    <>
      <PageHeader
        title={t('exports.title')}
        description={t('exports.subtitle')}
        actions={
          canCancel ? (
            <Button size="sm" onClick={() => setBaseGgufOpen(true)}>
              <Plus className="h-3.5 w-3.5" aria-hidden />
              {t('exports.baseGguf.button')}
            </Button>
          ) : undefined
        }
      />
      <PageBody className="space-y-4">
        {isLoading && <LoadingPanel rows={5} />}
        {error && !data && <PageError error={error} onRetry={() => void refetch()} />}

        {data && (
          <Panel>
            <DataTable
              columns={columns}
              rows={data.items}
              rowKey={(row) => row.id}
              onRowClick={(row) => setSelected(row.id === selected ? null : row.id)}
              selectedKeys={new Set(selected ? [selected] : [])}
              empty={
                <EmptyState
                  icon={PackageOpen}
                  title={t('exports.emptyTitle')}
                  description={t('exports.emptyBody')}
                  action={
                    <Link to="/app/registry">
                      <Button size="sm" variant="secondary">
                        {t('insights.roadmap.steps.export.cta')}
                      </Button>
                    </Link>
                  }
                />
              }
            />
            <Pagination total={data.total} limit={limit} offset={offset} onChange={setOffset} />
          </Panel>
        )}

        {selected && (
          <ExportDetail
            key={selected}
            exportId={selected}
            row={selectedRow}
            canDelete={canDelete}
            canPublish={canPublish}
            onClose={() => setSelected(null)}
            onDeleted={() => {
              setSelected(null)
              void refetch()
            }}
          />
        )}
      </PageBody>
      <BaseModelGgufDialog
        open={baseGgufOpen}
        onClose={() => setBaseGgufOpen(false)}
        projectId={projectId ?? null}
        onCreated={(job) => {
          toast('ok', t('exports.baseGguf.started'))
          setSelected(job.id)
          void refetch()
        }}
      />
    </>
  )
}
