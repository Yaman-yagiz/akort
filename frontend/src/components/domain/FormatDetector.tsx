import { FileSearch, Upload } from 'lucide-react'
import { useRef, useState, type DragEvent } from 'react'
import { useTranslation } from 'react-i18next'
import { Alert, Badge, Progress, Spinner } from '@/components/ui'
import { DataTable, type Column } from '@/components/ui/table'
import { useDetectDatasetFormat } from '@/hooks/queries'
import { ApiError } from '@/lib/api'
import { readHead, type FormatDetection } from '@/lib/datasetFormats'
import { formatBytes } from '@/lib/format'
import { cn } from '@/lib/utils'
import { templateName } from '@/lib/templateName'

const PREVIEW_COLUMNS = 6

function cellText(value: unknown): string {
  if (value === null || value === undefined) return '—'
  if (typeof value === 'object') return JSON.stringify(value)
  return String(value)
}

/**
 * File-first dataset creation (R20): as soon as a file is chosen, its first
 * lines are sent to the server, the format is detected and 5 rows are previewed.
 *
 * The whole file is NOT READ or uploaded; only the first ~256 KB. The actual
 * upload happens when the form is submitted. Detection runs on the server with
 * the platform's own validation pipeline: a row that looks valid in the preview
 * is not rejected later.
 */
export function FormatDetector({
  file,
  onFile,
  detection,
  onDetection,
  uploadProgress,
}: {
  file: File | null
  onFile: (file: File | null) => void
  detection: FormatDetection | null
  onDetection: (detection: FormatDetection | null) => void
  /** 0-100 during upload; null when there is no upload. */
  uploadProgress: number | null
}) {
  const { t } = useTranslation()
  const detect = useDetectDatasetFormat()
  const [dragOver, setDragOver] = useState(false)
  const [readError, setReadError] = useState<string | null>(null)
  const requestId = useRef(0)

  async function handleFile(next: File | null) {
    const current = ++requestId.current
    onFile(next)
    onDetection(null)
    setReadError(null)
    if (!next) return
    try {
      const head = await readHead(next)
      if (current !== requestId.current) return
      if (!head.trim()) {
        setReadError(t('trainingForm.dataset.emptyFile'))
        return
      }
      const result = await detect.mutateAsync(head)
      // If the user chose another file in the meantime, the old result is not written.
      if (current === requestId.current) onDetection(result)
    } catch (exception) {
      if (current !== requestId.current) return
      setReadError(exception instanceof ApiError ? exception.message : t('errors.unknown'))
    }
  }

  function onDrop(event: DragEvent<HTMLLabelElement>) {
    event.preventDefault()
    setDragOver(false)
    void handleFile(event.dataTransfer.files?.[0] ?? null)
  }

  const top = detection?.candidates[0]
  const detected = detection?.detected ?? null
  const columns = (detection?.columns ?? []).slice(0, PREVIEW_COLUMNS)
  const previewColumns: Column<Record<string, unknown>>[] = columns.map((column, index) => ({
    key: column,
    header: <code className="font-mono text-2xs">{column}</code>,
    primary: index === 0,
    cell: (row) => (
      <span className="block max-w-md truncate font-mono text-2xs" title={cellText(row[column])}>
        {cellText(row[column])}
      </span>
    ),
  }))

  return (
    <div className="space-y-3">
      <label
        onDragOver={(event) => {
          event.preventDefault()
          setDragOver(true)
        }}
        onDragLeave={() => setDragOver(false)}
        onDrop={onDrop}
        className={cn(
          'flex cursor-pointer flex-col items-center justify-center gap-1.5 rounded-panel border border-dashed px-4 py-8 text-center text-xs transition-colors',
          'focus-within:border-signal focus-within:ring-1 focus-within:ring-signal',
          dragOver
            ? 'border-signal bg-signal/10 text-ink'
            : 'border-line-strong bg-surface-sunken text-ink-muted hover:border-signal hover:text-ink',
        )}
      >
        <Upload className="h-4 w-4" aria-hidden />
        <span className="font-medium text-ink">
          {file ? `${file.name} · ${formatBytes(file.size)}` : t('trainingForm.dataset.drop')}
        </span>
        <span className="text-2xs text-ink-faint">
          {file ? t('trainingForm.dataset.change') : t('trainingForm.dataset.dropHint')}
        </span>
        <input
          type="file"
          accept=".jsonl,.json,application/x-ndjson"
          className="sr-only"
          aria-label={t('datasets.upload')}
          onChange={(event) => void handleFile(event.target.files?.[0] ?? null)}
        />
      </label>

      {uploadProgress !== null && uploadProgress > 0 && (
        <Progress value={uploadProgress} showLabel tone="signal" />
      )}

      {detect.isPending && (
        <p className="flex items-center gap-2 text-xs text-ink-muted" role="status">
          <Spinner className="h-3.5 w-3.5" />
          {t('trainingForm.dataset.detecting')}
        </p>
      )}
      {readError && <Alert tone="danger">{readError}</Alert>}

      {detection && (
        <div className="space-y-3" aria-live="polite">
          {detected && top ? (
            <Alert
              tone={top.valid_rows === top.checked_rows ? 'ok' : 'warn'}
              title={t('trainingForm.dataset.detected', { format: detected })}
            >
              <p>
                {t('trainingForm.dataset.validRows', {
                  valid: top.valid_rows,
                  total: top.checked_rows,
                })}
              </p>
              {top.errors.map((rowError) => (
                <p key={`${rowError.line}-${rowError.code}`} className="font-mono text-2xs">
                  {t('trainingForm.dataset.rowError', {
                    line: rowError.line,
                    message: rowError.message,
                  })}
                </p>
              ))}
              {top.templates.length > 0 && (
                <div className="mt-1.5 flex flex-wrap items-center gap-1.5">
                  <span>{t('trainingForm.dataset.trainsWith')}</span>
                  {top.templates.map((template) => (
                    <Badge key={template.key} tone="signal">
                      {templateName(template)}
                    </Badge>
                  ))}
                </div>
              )}
            </Alert>
          ) : (
            <Alert tone="warn" title={t('trainingForm.dataset.undetectedTitle')}>
              {t('trainingForm.dataset.undetected')}
            </Alert>
          )}

          {detection.candidates.length > 1 && (
            <p className="text-2xs text-ink-faint">
              {t('trainingForm.dataset.otherCandidates', {
                formats: detection.candidates
                  .slice(1)
                  .map((candidate) => candidate.format)
                  .join(', '),
              })}
            </p>
          )}

          {detection.parse_errors.map((parseError) => (
            <Alert key={parseError.line} tone="warn">
              {t('trainingForm.dataset.rowError', {
                line: parseError.line,
                message: parseError.message,
              })}
            </Alert>
          ))}

          {detection.preview.length > 0 && (
            <div className="rounded-panel border border-line">
              <p className="flex items-center gap-1.5 border-b border-line px-3 py-2 text-xs font-medium text-ink">
                <FileSearch className="h-3.5 w-3.5 text-ink-faint" aria-hidden />
                {t('trainingForm.dataset.preview', { count: detection.preview.length })}
                {detection.columns.length > PREVIEW_COLUMNS && (
                  <span className="font-normal text-ink-faint">
                    {t('trainingForm.dataset.moreColumns', {
                      count: detection.columns.length - PREVIEW_COLUMNS,
                    })}
                  </span>
                )}
              </p>
              <DataTable
                dense
                columns={previewColumns}
                rows={detection.preview}
                rowKey={(row) => String(detection.preview.indexOf(row))}
              />
            </div>
          )}
        </div>
      )}
    </div>
  )
}
