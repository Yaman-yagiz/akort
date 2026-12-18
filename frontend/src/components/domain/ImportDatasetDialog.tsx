import { Download, Search } from 'lucide-react'
import { useState } from 'react'
import { useTranslation } from 'react-i18next'
import { useNavigate } from 'react-router-dom'
import {
  Alert,
  Badge,
  Button,
  Checkbox,
  Dialog,
  Field,
  Input,
  NumberField,
  SegmentedControl,
  Select,
  Switch,
  toast,
} from '@/components/ui'
import { useImportRemoteDataset, useInspectRemoteDataset } from '@/hooks/queries'
import { ApiError } from '@/lib/api'
import { formatNumber } from '@/lib/format'
import type { RemoteInspectResult, Uuid } from '@/lib/types'

// A prompt field longer than this average gets a warning (~600+ Turkish tokens).
const LONG_PROMPT_CHARS = 2000

function averageLength(rows: Array<Record<string, unknown>>, column: string): number {
  const lengths = rows.map((row) => String(row[column] ?? '').length)
  return lengths.length ? Math.round(lengths.reduce((a, b) => a + b, 0) / lengths.length) : 0
}

const FORMATS: Array<{ format: string; task: string; modality: string }> = [
  { format: 'text-classification', task: 'text-classification', modality: 'text' },
  { format: 'instruction', task: 'llm-sft', modality: 'text' },
  { format: 'preference', task: 'llm-preference', modality: 'text' },
  { format: 'raw-text', task: 'llm-pretrain', modality: 'text' },
  { format: 'embedding-triplet', task: 'embedding', modality: 'text' },
  { format: 'rerank-pair', task: 'reranking', modality: 'text' },
  { format: 'tabular', task: 'tabular-classification', modality: 'tabular' },
]

/**
 * Importing a dataset from a remote source (Hugging Face / Kaggle).
 *
 * Two steps: first the source is INSPECTED (columns and sample rows are read,
 * no record is created), then the field mapping is confirmed and the import is
 * queued. The fetched rows go through the platform's EXISTING validation pipeline.
 */
export function ImportDatasetDialog({
  open,
  onClose,
  projectId,
}: {
  open: boolean
  onClose: () => void
  projectId: Uuid | null
}) {
  const { t } = useTranslation()
  const navigate = useNavigate()
  const [sourceType, setSourceType] = useState('huggingface')
  const [ref, setRef] = useState('')
  const [formatIndex, setFormatIndex] = useState(0)
  const [name, setName] = useState('')
  const [limit, setLimit] = useState(5000)
  // Default: the WHOLE source. It used to be cut silently at 5,000 rows;
  // only 5,000 rows of a 13,954-row dataset were imported and trained.
  const [allRows, setAllRows] = useState(true)
  const [config, setConfig] = useState('')
  const [split, setSplit] = useState('')
  const [file, setFile] = useState('')
  const [mapping, setMapping] = useState<Record<string, string>>({})
  const [keepColumns, setKeepColumns] = useState<string[]>([])
  const [dropDuplicates, setDropDuplicates] = useState(false)
  const [found, setFound] = useState<RemoteInspectResult | null>(null)
  const [error, setError] = useState<string | null>(null)

  const inspect = useInspectRemoteDataset()
  const startImport = useImportRemoteDataset()
  const target = FORMATS[formatIndex]

  const fail = (exception: unknown) =>
    setError(exception instanceof ApiError ? exception.message : t('errors.unknown'))

  // When the source (type or address) changes, the previous inspection is invalid.
  // The old inspection used to stay when the address changed: "Ice aktar" imported
  // the dataset inspected EARLIER, and a new inspection sent the previous source's
  // config/split/file to the new source.
  const forgetSource = () => {
    setFound(null)
    setConfig('')
    setSplit('')
    setFile('')
  }

  const reset = () => {
    setFound(null)
    setMapping({})
    setKeepColumns([])
    setDropDuplicates(false)
    setError(null)
    onClose()
  }

  const runInspect = async () => {
    setError(null)
    setFound(null)
    try {
      const result = await inspect.mutateAsync({
        source_type: sourceType,
        source_ref: ref.trim(),
        dataset_format: target.format,
        config: config || undefined,
        split: split || undefined,
        file: file || undefined,
      })
      setFound(result)
      setMapping(result.suggested_mapping)
      setKeepColumns([])
      setConfig(result.config ?? '')
      setSplit(result.split ?? '')
      setFile(result.file ?? '')
      if (!name.trim()) setName(result.ref.split('/').pop() ?? result.ref)
    } catch (exception) {
      fail(exception)
    }
  }

  const missing = (found?.required_fields ?? []).filter((field) => !mapping[field])
  const maxRows = found?.max_rows ?? 200000
  const totalRows = found?.total_rows ?? null
  const importLimit = allRows ? Math.min(totalRows ?? maxRows, maxRows) : limit
  // The long fields among those that make up the prompt (instruction, input): the root
  // cause (2026-10-03) was mapping the law text to `input`; the prompt filled the 1024
  // tokens and 81% of the answers were cut from training.
  const longFields =
    target.format === 'instruction'
      ? (['instruction', 'input'] as const)
          .map((field) => ({ field, column: mapping[field] }))
          .filter(({ column }) => Boolean(column))
          .map(({ column }) => ({ column, chars: averageLength(found?.rows ?? [], column) }))
          .filter(({ chars }) => chars > LONG_PROMPT_CHARS)
      : []
  const fields = [...(found?.required_fields ?? []), ...(found?.optional_fields ?? [])]
  // Unmapped columns can be kept as extra fields (not used in training): for
  // `group_by` in the split, the context prefix of the RAG corpus or the source
  // text of the query set. A column named like a schema field would collide with it.
  const mappedColumns = new Set(Object.values(mapping).filter(Boolean))
  const keepable = (found?.columns ?? []).filter(
    (column) => !mappedColumns.has(column) && !fields.includes(column) && !column.startsWith('__'),
  )
  const keptColumns = keepColumns.filter((column) => keepable.includes(column))

  return (
    <Dialog
      open={open}
      onClose={reset}
      title={t('datasets.import.title')}
      description={t('datasets.import.subtitle')}
    >
      <div className="space-y-3">
        <SegmentedControl
          value={sourceType}
          onValueChange={(value) => {
            setSourceType(value)
            forgetSource()
          }}
          options={[
            { value: 'huggingface', label: 'Hugging Face' },
            { value: 'kaggle', label: 'Kaggle' },
          ]}
        />

        <div className="grid gap-3 sm:grid-cols-2">
          <Field label={t('datasets.import.ref')} hint={t('datasets.import.refHint')} required>
            <Input
              value={ref}
              onChange={(event) => {
                setRef(event.target.value)
                if (found || config || split || file) forgetSource()
              }}
              placeholder={sourceType === 'kaggle' ? 'heptapod/titanic' : 'stanfordnlp/imdb'}
            />
          </Field>
          <Field label={t('datasets.format')}>
            <Select
              value={String(formatIndex)}
              onChange={(event) => {
                setFormatIndex(Number(event.target.value))
                setFound(null)
              }}
              aria-label={t('datasets.format')}
            >
              {FORMATS.map((entry, index) => (
                <option key={entry.format} value={index}>
                  {entry.format}
                </option>
              ))}
            </Select>
          </Field>
        </div>

        <Button
          variant="secondary"
          disabled={!ref.trim()}
          loading={inspect.isPending}
          onClick={runInspect}
        >
          <Search className="h-3.5 w-3.5" aria-hidden />
          {t('datasets.import.inspect')}
        </Button>

        {error && <Alert tone="danger">{error}</Alert>}

        {found && (
          <>
            {/* config/split on Hugging Face, the file in the archive on Kaggle. */}
            {found.available.length > 1 && (
              <Field label={t('datasets.import.split')}>
                <Select
                  value={`${config}|${split}`}
                  onChange={(event) => {
                    const [nextConfig, nextSplit] = event.target.value.split('|')
                    setConfig(nextConfig)
                    setSplit(nextSplit)
                  }}
                  aria-label={t('datasets.import.split')}
                >
                  {found.available.map((entry) => (
                    <option
                      key={`${entry.config}|${entry.split}`}
                      value={`${entry.config}|${entry.split}`}
                    >
                      {entry.config} / {entry.split}
                    </option>
                  ))}
                </Select>
              </Field>
            )}
            {found.available_files.length > 1 && (
              <Field label={t('datasets.import.file')}>
                <Select
                  value={file}
                  onChange={(event) => setFile(event.target.value)}
                  aria-label={t('datasets.import.file')}
                >
                  {found.available_files.map((entry) => (
                    <option key={entry} value={entry}>
                      {entry}
                    </option>
                  ))}
                </Select>
              </Field>
            )}

            <div className="rounded-panel border border-line bg-surface-sunken px-3 py-2.5">
              <p className="label-caps">{t('datasets.import.columns')}</p>
              <p className="mt-1 flex flex-wrap gap-1">
                {found.columns.map((column) => (
                  <Badge key={column}>{column}</Badge>
                ))}
              </p>
              <p className="label-caps mt-2">{t('datasets.import.sample')}</p>
              <pre className="mt-0.5 max-h-24 overflow-auto whitespace-pre-wrap break-all text-2xs text-ink-muted">
                {JSON.stringify(found.rows[0] ?? {}, null, 1).slice(0, 600)}
              </pre>
            </div>

            <div className="space-y-2">
              <p className="label-caps">{t('datasets.import.mapping')}</p>
              {fields.map((field) => (
                <Field key={field} label={field} required={found.required_fields.includes(field)}>
                  <Select
                    value={mapping[field] ?? ''}
                    onChange={(event) =>
                      setMapping((current) => ({ ...current, [field]: event.target.value }))
                    }
                    aria-label={field}
                  >
                    <option value="">—</option>
                    {found.columns.map((column) => (
                      <option key={column} value={column}>
                        {column}
                      </option>
                    ))}
                  </Select>
                </Field>
              ))}
              {missing.length > 0 && (
                <Alert tone="warn">
                  {t('datasets.import.mappingMissing', { fields: missing.join(', ') })}
                </Alert>
              )}
              {longFields.map(({ column, chars }) => (
                <Alert key={column} tone="warn">
                  {t('datasets.import.longField', { column, chars: formatNumber(chars) })}
                </Alert>
              ))}
            </div>

            {keepable.length > 0 && (
              <div className="space-y-1.5">
                <p className="label-caps">{t('datasets.import.keepColumns')}</p>
                <p className="text-2xs text-ink-faint">{t('datasets.import.keepColumnsHint')}</p>
                <div className="flex flex-wrap gap-x-4 gap-y-1.5">
                  {keepable.map((column) => (
                    <Checkbox
                      key={column}
                      label={column}
                      checked={keptColumns.includes(column)}
                      onChange={(event) =>
                        setKeepColumns((current) =>
                          event.target.checked
                            ? [...current, column]
                            : current.filter((item) => item !== column),
                        )
                      }
                    />
                  ))}
                </div>
              </div>
            )}

            <div className="grid gap-3 sm:grid-cols-2">
              <Field label={t('datasets.name')} required>
                <Input value={name} onChange={(event) => setName(event.target.value)} />
              </Field>
              {!allRows && (
                <Field label={t('datasets.import.limit')} hint={t('datasets.import.limitHint')}>
                  <NumberField
                    value={limit}
                    onValueChange={setLimit}
                    min={1}
                    max={maxRows}
                    step={1000}
                    aria-label={t('datasets.import.limit')}
                  />
                </Field>
              )}
            </div>
            <Switch
              checked={allRows}
              onChange={(event) => setAllRows(event.target.checked)}
              label={
                totalRows !== null
                  ? t('datasets.import.allRows', { rows: formatNumber(totalRows) })
                  : t('datasets.import.allRowsUnknown', { max: formatNumber(maxRows) })
              }
              description={t('datasets.import.allRowsHint')}
            />
            <Switch
              checked={dropDuplicates}
              onChange={(event) => setDropDuplicates(event.target.checked)}
              label={t('datasets.import.dropDuplicates')}
              description={t('datasets.import.dropDuplicatesHint')}
            />
            {totalRows !== null && totalRows > maxRows ? (
              <Alert tone="warn">
                {t('datasets.import.tooManyRows', {
                  rows: formatNumber(totalRows),
                  max: formatNumber(maxRows),
                })}
              </Alert>
            ) : (
              totalRows !== null &&
              !allRows && (
                <p className="text-2xs text-ink-faint">
                  {t('datasets.import.totalRows', { rows: formatNumber(totalRows) })}
                </p>
              )
            )}
          </>
        )}

        <div className="flex justify-end gap-2 pt-1">
          <Button variant="ghost" onClick={reset}>
            {t('app.cancel')}
          </Button>
          <Button
            variant="primary"
            disabled={!found || !projectId || !name.trim() || missing.length > 0}
            loading={startImport.isPending}
            onClick={async () => {
              if (!found || !projectId) return
              setError(null)
              try {
                const created = await startImport.mutateAsync({
                  project_id: projectId,
                  name: name.trim(),
                  source_type: sourceType,
                  source_ref: found.ref,
                  dataset_format: target.format,
                  modality: target.modality,
                  task_type: target.task,
                  config: config || undefined,
                  split: split || undefined,
                  file: file || undefined,
                  mapping,
                  limit: importLimit,
                  keep_columns: keptColumns,
                  drop_duplicates: dropDuplicates,
                })
                toast('ok', t('datasets.import.queued'))
                reset()
                navigate(`/app/datasets/${created.id}`)
              } catch (exception) {
                fail(exception)
              }
            }}
          >
            <Download className="h-3.5 w-3.5" aria-hidden />
            {t('datasets.import.start')}
          </Button>
        </div>
      </div>
    </Dialog>
  )
}
