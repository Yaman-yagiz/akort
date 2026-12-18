import { AlertTriangle, FileUp, FolderOpen, HardDrive, Search, Trash2 } from 'lucide-react'
import { useMemo, useRef, useState } from 'react'
import { useTranslation } from 'react-i18next'
import {
  Alert,
  Badge,
  Button,
  Checkbox,
  Dialog,
  Field,
  Input,
  Progress,
  SegmentedControl,
  toast,
} from '@/components/ui'
import {
  useBaseModels,
  useDeleteBaseModel,
  useImportLocalModel,
  useInspectLocalModel,
  useLocalModels,
} from '@/hooks/queries'
import { ApiError } from '@/lib/api'
import { formatBytes, formatNumber, formatParamCount } from '@/lib/format'
import {
  type UploadProgress,
  type UploadSelection,
  abortLocalUpload,
  prepareSelection,
  uploadLocalModel,
} from '@/lib/localModelUpload'
import type { BaseModel, LocalModelCandidate, LocalModelPreview } from '@/lib/types'

type Tab = 'server' | 'upload' | 'added'

/**
 * Local models (GitHub #4): the model directory and the Ollama store on the
 * server, upload from the computer, local models added to the catalogue.
 *
 * The same two steps as the Hugging Face import: first it is INSPECTED (no
 * weights are read), the user sees what will be written, then it is added to
 * the catalogue. GGUF is only used in inference sessions (llama.cpp).
 */
export function LocalModelsDialog({ open, onClose }: { open: boolean; onClose: () => void }) {
  const { t } = useTranslation()
  const [tab, setTab] = useState<Tab>('server')
  const [preview, setPreview] = useState<LocalModelPreview | null>(null)
  const [error, setError] = useState<string | null>(null)
  const inspect = useInspectLocalModel()

  const fail = (exception: unknown) =>
    setError(exception instanceof ApiError ? exception.message : t('errors.unknown'))

  async function inspectPath(path: string) {
    setError(null)
    setPreview(null)
    try {
      setPreview(await inspect.mutateAsync(path))
    } catch (exception) {
      fail(exception)
    }
  }

  function close() {
    setPreview(null)
    setError(null)
    setTab('server')
    onClose()
  }

  return (
    <Dialog
      open={open}
      onClose={close}
      size="lg"
      title={t('localModels.title')}
      description={t('localModels.subtitle')}
    >
      <div className="space-y-3">
        <SegmentedControl
          aria-label={t('localModels.title')}
          size="sm"
          value={tab}
          onValueChange={(value) => {
            setTab(value)
            setPreview(null)
            setError(null)
          }}
          options={(['server', 'upload', 'added'] as const).map((value) => ({
            value,
            label: t(`localModels.tabs.${value}`),
          }))}
        />

        {tab === 'server' && (
          <ServerModels
            open={open}
            inspecting={inspect.isPending ? inspect.variables : undefined}
            onInspect={inspectPath}
          />
        )}
        {tab === 'upload' && <UploadModel open={open} onUploaded={inspectPath} onError={fail} />}
        {tab === 'added' && <AddedModels />}

        {error && <Alert tone="danger">{error}</Alert>}
        {preview && tab !== 'added' && (
          <PreviewCard
            preview={preview}
            onImported={() => {
              setPreview(null)
              setTab('added')
            }}
            onError={fail}
          />
        )}
      </div>
    </Dialog>
  )
}

function SourceBadge({ source }: { source: string }) {
  const { t } = useTranslation()
  return <Badge tone="outline">{t(`localModels.sources.${source}` as never)}</Badge>
}

function FormatBadge({ format, quantization }: { format: string; quantization?: string | null }) {
  return (
    <Badge tone={format === 'gguf' ? 'data' : 'ok'}>
      {format === 'gguf' ? `GGUF${quantization ? ` ${quantization}` : ''}` : 'HF'}
    </Badge>
  )
}

function ServerModels({
  open,
  inspecting,
  onInspect,
}: {
  open: boolean
  inspecting: string | undefined
  onInspect: (path: string) => void
}) {
  const { t } = useTranslation()
  const listing = useLocalModels(open)
  const data = listing.data

  if (listing.isLoading) return <p className="text-xs text-ink-muted">{t('app.loading')}</p>
  if (!data) return null
  if (!data.enabled) {
    return (
      <Alert tone="info" title={t('localModels.disabledTitle')}>
        {t('localModels.disabled')}
      </Alert>
    )
  }
  return (
    <div className="space-y-2">
      <p className="text-2xs text-ink-muted">
        {t('localModels.roots')}{' '}
        {data.roots.map((root) => (
          <span key={root.path} className="mr-2 font-mono">
            {root.path} ({t(`localModels.sources.${root.source}` as never)})
          </span>
        ))}
      </p>
      {data.candidates.length === 0 ? (
        <Alert tone="info">{t('localModels.empty')}</Alert>
      ) : (
        <ul
          className="max-h-72 divide-y divide-line overflow-y-auto rounded-panel border border-line"
          aria-label={t('localModels.tabs.server')}
        >
          {data.candidates.map((item) => (
            <CandidateRow
              key={item.path}
              item={item}
              busy={inspecting === item.path}
              onInspect={() => onInspect(item.path)}
            />
          ))}
        </ul>
      )}
      {data.truncated && <p className="text-2xs text-ink-faint">{t('localModels.truncated')}</p>}
    </div>
  )
}

function CandidateRow({
  item,
  busy,
  onInspect,
}: {
  item: LocalModelCandidate
  busy: boolean
  onInspect: () => void
}) {
  const { t } = useTranslation()
  return (
    <li className="flex items-center gap-3 px-3 py-2">
      <div className="min-w-0 flex-1">
        <p className="flex flex-wrap items-center gap-1.5 text-sm text-ink">
          <span className="truncate">{item.name}</span>
          <FormatBadge format={item.format} />
          <SourceBadge source={item.source} />
          {item.imported_base_model_id && <Badge tone="ok">{t('localModels.imported')}</Badge>}
        </p>
        <p className="truncate font-mono text-2xs text-ink-faint" title={item.path}>
          {item.path} · {formatBytes(item.size_bytes)}
          {item.file_count > 1 ? ` · ${t('localModels.files', { count: item.file_count })}` : ''}
        </p>
      </div>
      <Button size="sm" variant="secondary" loading={busy} onClick={onInspect}>
        <Search className="h-3.5 w-3.5" aria-hidden />
        {t('localModels.inspect')}
      </Button>
    </li>
  )
}

function PreviewCard({
  preview,
  onImported,
  onError,
}: {
  preview: LocalModelPreview
  onImported: () => void
  onError: (exception: unknown) => void
}) {
  const { t } = useTranslation()
  const importModel = useImportLocalModel()
  const [name, setName] = useState(preview.display_name)
  const rows: Array<[string, string]> = [
    ['family', preview.family],
    [
      t('hardware.model.paramCount'),
      `${formatParamCount(preview.param_count)}${preview.param_count_estimated ? ' ~' : ''}`,
    ],
    ['context_length', formatNumber(preview.context_length)],
    [t('hardware.model.numLayers'), String(preview.num_layers ?? '—')],
    [
      `${t('hardware.model.attentionHeads')} / KV`,
      `${preview.num_attention_heads ?? '—'} / ${preview.num_key_value_heads ?? '—'}`,
    ],
    [t('localModels.size'), formatBytes(preview.weights_bytes ?? 0)],
    ['license', preview.license ?? '—'],
  ]
  return (
    <div className="space-y-3" data-testid="local-model-preview">
      <div className="rounded-panel border border-line bg-surface-sunken px-3 py-2.5">
        <p className="flex flex-wrap items-center gap-2 text-sm text-ink">
          {preview.display_name}
          <FormatBadge
            format={preview.weights_format}
            quantization={preview.weights_quantization}
          />
          <SourceBadge source={preview.source} />
          {preview.already_exists && (
            <Badge tone="warn">{t('hardware.import.alreadyExists')}</Badge>
          )}
        </p>
        <p className="mt-1 truncate font-mono text-2xs text-ink-faint" title={preview.local_path}>
          {preview.local_path}
        </p>
        <dl className="mt-2 grid grid-cols-2 gap-x-4 gap-y-1 sm:grid-cols-3">
          {rows.map(([label, value]) => (
            <div key={label} className="min-w-0">
              <dt className="label-caps">{label}</dt>
              <dd className="truncate font-mono text-2xs text-ink-muted">{value}</dd>
            </div>
          ))}
        </dl>
        <p className="mt-2 flex flex-wrap gap-1">
          {preview.task_types.map((task) => (
            <Badge key={task} tone="ok">
              {task}
            </Badge>
          ))}
        </p>
      </div>

      {preview.weights_format === 'gguf' && (
        <Alert tone="info">{t('localModels.ggufOnlyInference')}</Alert>
      )}
      {preview.warnings.map((code) => (
        <Alert key={code} tone="warn">
          <AlertTriangle className="h-3.5 w-3.5" aria-hidden />
          {t(`localModels.warnings.${code}` as never)}
        </Alert>
      ))}
      {preview.missing_for_vram.length > 0 && (
        <Alert tone="warn">
          {t('hardware.import.missingFields', { fields: preview.missing_for_vram.join(', ') })}
        </Alert>
      )}

      <Field label={t('localModels.displayName')}>
        <Input value={name} onChange={(event) => setName(event.target.value)} maxLength={200} />
      </Field>
      <div className="flex justify-end">
        <Button
          variant="primary"
          disabled={!name.trim()}
          loading={importModel.isPending}
          onClick={async () => {
            try {
              await importModel.mutateAsync({
                path: preview.local_path,
                display_name: name.trim() === preview.display_name ? undefined : name.trim(),
                overwrite: preview.already_exists,
              })
              toast('ok', t('localModels.done', { name: name.trim() }))
              onImported()
            } catch (exception) {
              onError(exception)
            }
          }}
        >
          <HardDrive className="h-3.5 w-3.5" aria-hidden />
          {preview.already_exists ? t('hardware.import.refresh') : t('localModels.addToCatalog')}
        </Button>
      </div>
    </div>
  )
}

function UploadModel({
  open,
  onUploaded,
  onError,
}: {
  open: boolean
  onUploaded: (path: string) => void
  onError: (exception: unknown) => void
}) {
  const { t } = useTranslation()
  const listing = useLocalModels(open)
  const fileInput = useRef<HTMLInputElement>(null)
  const folderInput = useRef<HTMLInputElement>(null)
  const [selection, setSelection] = useState<UploadSelection | null>(null)
  const [name, setName] = useState('')
  const [progress, setProgress] = useState<UploadProgress | null>(null)
  const [uploading, setUploading] = useState(false)
  const controller = useRef<AbortController | null>(null)
  const uploadId = useRef<string | null>(null)

  if (listing.data && !listing.data.uploads_enabled) {
    return (
      <Alert tone="info" title={t('localModels.disabledTitle')}>
        {t('localModels.upload.disabled')}
      </Alert>
    )
  }

  function choose(files: FileList | null) {
    const chosen = prepareSelection(Array.from(files ?? []))
    setSelection(chosen)
    setProgress(null)
    const first = Array.from(files ?? [])[0]
    const folder = first?.webkitRelativePath?.split('/')[0]
    const base = folder || (chosen.items[0]?.path ?? '').replace(/\.gguf$/i, '')
    setName(base.slice(0, 120))
  }

  async function start() {
    if (!selection || !selection.format) return
    controller.current = new AbortController()
    setUploading(true)
    try {
      const done = await uploadLocalModel(name.trim(), selection, {
        onProgress: setProgress,
        onStarted: (id) => {
          uploadId.current = id
        },
        signal: controller.current.signal,
      })
      toast('ok', t('localModels.upload.uploaded'))
      setSelection(null)
      uploadId.current = null
      onUploaded(done.path)
    } catch (exception) {
      if (!(exception instanceof DOMException && exception.name === 'AbortError')) {
        onError(exception)
      }
    } finally {
      setUploading(false)
    }
  }

  async function cancel() {
    controller.current?.abort()
    if (uploadId.current) {
      await abortLocalUpload(uploadId.current).catch(() => undefined)
      uploadId.current = null
    }
    setProgress(null)
    toast('info', t('localModels.upload.cancelled'))
  }

  const percent = progress && progress.totalBytes > 0 ? progress.sentBytes / progress.totalBytes : 0

  return (
    <div className="space-y-3">
      <p className="text-xs text-ink-muted">{t('localModels.upload.hint')}</p>
      <div className="flex flex-wrap gap-2">
        <input
          ref={fileInput}
          type="file"
          accept=".gguf"
          className="hidden"
          data-testid="local-upload-file"
          onChange={(event) => choose(event.target.files)}
        />
        <input
          ref={folderInput}
          type="file"
          multiple
          className="hidden"
          data-testid="local-upload-folder"
          {...{ webkitdirectory: '' }}
          onChange={(event) => choose(event.target.files)}
        />
        <Button variant="secondary" disabled={uploading} onClick={() => fileInput.current?.click()}>
          <FileUp className="h-3.5 w-3.5" aria-hidden />
          {t('localModels.upload.pickGguf')}
        </Button>
        <Button
          variant="secondary"
          disabled={uploading}
          onClick={() => folderInput.current?.click()}
        >
          <FolderOpen className="h-3.5 w-3.5" aria-hidden />
          {t('localModels.upload.pickFolder')}
        </Button>
      </div>

      {selection && (
        <div className="space-y-2 rounded-panel border border-line bg-surface-sunken p-3">
          {selection.format ? (
            <p className="text-xs text-ink" data-testid="local-upload-summary">
              {t('localModels.upload.selected', {
                format: selection.format === 'gguf' ? 'GGUF' : 'Hugging Face',
                count: selection.items.length,
                size: formatBytes(selection.totalBytes),
              })}
            </p>
          ) : (
            <Alert tone="warn">{t('localModels.upload.badSelection')}</Alert>
          )}
          {selection.skipped.length > 0 && (
            <p className="text-2xs text-ink-faint">
              {t('localModels.upload.skipped', {
                files: selection.skipped.slice(0, 8).join(', '),
                count: selection.skipped.length,
              })}
            </p>
          )}
          {selection.format && (
            <Field label={t('localModels.upload.name')}>
              <Input
                value={name}
                onChange={(event) => setName(event.target.value)}
                maxLength={120}
                disabled={uploading}
              />
            </Field>
          )}
          {progress && (
            <div className="space-y-1">
              <Progress value={percent * 100} showLabel />
              <p className="text-2xs text-ink-muted">
                {t('localModels.upload.progress', {
                  sent: formatBytes(progress.sentBytes),
                  total: formatBytes(progress.totalBytes),
                })}
              </p>
            </div>
          )}
          <div className="flex justify-end gap-2">
            {uploading && (
              <Button variant="ghost" onClick={() => void cancel()}>
                {t('app.cancel')}
              </Button>
            )}
            <Button
              variant="primary"
              disabled={!selection.format || !name.trim() || uploading}
              loading={uploading}
              onClick={() => void start()}
            >
              <FileUp className="h-3.5 w-3.5" aria-hidden />
              {t('localModels.upload.start')}
            </Button>
          </div>
        </div>
      )}
    </div>
  )
}

function AddedModels() {
  const { t } = useTranslation()
  // Fetched while the tab is open (while the dialog is closed the component is not drawn).
  const models = useBaseModels({ limit: 200 })
  const local = useMemo(
    () => (models.data?.items ?? []).filter((model) => model.source && model.source !== 'hf'),
    [models.data],
  )
  if (models.isLoading) return <p className="text-xs text-ink-muted">{t('app.loading')}</p>
  if (local.length === 0) return <Alert tone="info">{t('localModels.added.empty')}</Alert>
  return (
    <ul
      className="max-h-80 divide-y divide-line overflow-y-auto rounded-panel border border-line"
      aria-label={t('localModels.tabs.added')}
    >
      {local.map((model) => (
        <AddedRow key={model.id} model={model} />
      ))}
    </ul>
  )
}

function AddedRow({ model }: { model: BaseModel }) {
  const { t } = useTranslation()
  const remove = useDeleteBaseModel()
  const [confirming, setConfirming] = useState(false)
  const [deleteFiles, setDeleteFiles] = useState(false)
  // Destructive action: the record's name is typed by hand (Section 13.2; the server checks too).
  const [typed, setTyped] = useState('')
  const uploaded = model.source === 'upload'
  return (
    <li className="space-y-2 px-3 py-2">
      <div className="flex items-center gap-3">
        <div className="min-w-0 flex-1">
          <p className="flex flex-wrap items-center gap-1.5 text-sm text-ink">
            <span className="truncate">{model.display_name}</span>
            <FormatBadge
              format={model.weights_format ?? 'hf'}
              quantization={model.weights_quantization}
            />
            <SourceBadge source={model.source ?? 'local'} />
          </p>
          <p className="truncate font-mono text-2xs text-ink-faint" title={model.local_path ?? ''}>
            {model.local_path} · {formatParamCount(model.param_count)}
            {model.weights_bytes ? ` · ${formatBytes(model.weights_bytes)}` : ''}
          </p>
        </div>
        {!confirming && (
          <Button
            size="sm"
            variant="ghost"
            aria-label={t('localModels.added.removeNamed', { name: model.display_name })}
            onClick={() => setConfirming(true)}
          >
            <Trash2 className="h-3.5 w-3.5" aria-hidden />
            {t('localModels.added.remove')}
          </Button>
        )}
      </div>
      {confirming && (
        <div className="flex flex-wrap items-center justify-end gap-3 rounded-panel bg-surface-sunken p-2">
          <p className="w-full text-2xs text-ink-muted">{t('localModels.added.removeHint')}</p>
          <Field
            className="mr-auto min-w-[12rem] flex-1"
            label={
              <>
                {t('app.typeToConfirm')}{' '}
                <span className="font-mono text-signal">{model.display_name}</span>
              </>
            }
          >
            <Input
              value={typed}
              onChange={(event) => setTyped(event.target.value)}
              autoComplete="off"
              spellCheck={false}
            />
          </Field>
          {uploaded && (
            <Checkbox
              checked={deleteFiles}
              onChange={(event) => setDeleteFiles(event.target.checked)}
              label={t('localModels.added.deleteFiles')}
            />
          )}
          <Button
            size="sm"
            variant="ghost"
            onClick={() => {
              setConfirming(false)
              setTyped('')
            }}
          >
            {t('app.cancel')}
          </Button>
          <Button
            size="sm"
            variant="danger"
            disabled={typed !== model.display_name}
            loading={remove.isPending}
            onClick={async () => {
              try {
                const result = await remove.mutateAsync({
                  id: model.id,
                  deleteFiles,
                  confirmName: typed,
                })
                toast(
                  'ok',
                  t(result.disabled ? 'localModels.added.disabled' : 'localModels.added.removed', {
                    name: model.display_name,
                  }),
                )
              } catch (exception) {
                toast(
                  'danger',
                  exception instanceof ApiError ? exception.message : t('errors.unknown'),
                )
              }
              setConfirming(false)
              setTyped('')
            }}
          >
            {t('localModels.added.confirm')}
          </Button>
        </div>
      )}
    </li>
  )
}
