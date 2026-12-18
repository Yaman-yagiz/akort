import { ArrowLeft, Download } from 'lucide-react'
import { useState } from 'react'
import { useTranslation } from 'react-i18next'
import { Link, useNavigate } from 'react-router-dom'
import { FormatDetector } from '@/components/domain/FormatDetector'
import { PageBody, PageHeader } from '@/components/layout/AppShell'
import {
  Alert,
  Badge,
  Button,
  Checkbox,
  Field,
  Input,
  Panel,
  PanelBody,
  PanelHeader,
  Select,
  Textarea,
  toast,
} from '@/components/ui'
import { useDatasetFormats } from '@/hooks/queries'
import { ApiError, api } from '@/lib/api'
import { splitRatiosValid, type FormatDetection } from '@/lib/datasetFormats'
import { formatDecimal } from '@/lib/format'
import { templateName } from '@/lib/templateName'
import { cn } from '@/lib/utils'
import { useUiStore } from '@/store/ui'
import type { DatasetFile, DatasetVersion, Uuid } from '@/lib/types'

const CHUNK_SIZE = 8 * 1024 * 1024

/** Audio/image manifests point to files; the sample is the manifest only. */
const MEDIA_FORMATS = new Set(['asr-manifest', 'audio-classification', 'image-classification'])

function baseName(filename: string): string {
  return filename.replace(/\.(jsonl|json|ndjson)$/i, '')
}

/**
 * Dataset creation: file first (R20).
 *
 * The format used to be chosen first and the file uploaded afterwards; a wrong
 * choice only showed up in validation after the upload finished. Now, once a
 * file is selected, the format is detected from the first rows and previewed;
 * the format selection is filled by detection and the user can change it. A
 * sample file can be downloaded for each format; the sum of the split ratios
 * is validated live.
 */
export default function DatasetCreatePage() {
  const { t } = useTranslation()
  const navigate = useNavigate()
  const projectId = useUiStore((state) => state.activeProjectId)
  const { data: formatData, isLoading: formatsLoading } = useDatasetFormats()
  const formats = Array.isArray(formatData) ? formatData : []

  const [file, setFile] = useState<File | null>(null)
  const [detection, setDetection] = useState<FormatDetection | null>(null)
  const [format, setFormat] = useState('')
  const [formatTouched, setFormatTouched] = useState(false)
  const [name, setName] = useState('')
  const [nameTouched, setNameTouched] = useState(false)
  const [description, setDescription] = useState('')
  const [classification, setClassification] = useState('internal')
  const [license, setLicense] = useState('')
  const [retentionNote, setRetentionNote] = useState('')
  const [deidentified, setDeidentified] = useState(false)
  const [trainRatio, setTrainRatio] = useState(0.8)
  const [validationRatio, setValidationRatio] = useState(0.1)
  const [testRatio, setTestRatio] = useState(0.1)
  const [stratify, setStratify] = useState(true)
  const [seed, setSeed] = useState(42)
  const [busy, setBusy] = useState(false)
  const [progress, setProgress] = useState<number | null>(null)
  const [error, setError] = useState<string | null>(null)

  const selectedFormat = formats.find((option) => option.format === format)
  const ratioSum = trainRatio + validationRatio + testRatio
  const ratiosValid = splitRatiosValid(trainRatio, validationRatio, testRatio)
  const canSubmit = Boolean(
    projectId && name.trim() && file && selectedFormat && ratiosValid && !busy,
  )
  const stratifyField =
    format === 'text-classification' ? 'label' : format === 'asr-manifest' ? 'speaker_id' : null

  function handleFile(next: File | null) {
    setFile(next)
    if (next && !nameTouched) setName(baseName(next.name))
  }

  function handleDetection(result: FormatDetection | null) {
    setDetection(result)
    // If the user picked the format by hand, detection does not overwrite it.
    if (result?.detected && !formatTouched) setFormat(result.detected)
  }

  async function downloadSample(target: string) {
    try {
      const text = await api.get<string>(`/v1/dataset-formats/${target}/sample`)
      const blob = new Blob([typeof text === 'string' ? text : JSON.stringify(text)], {
        type: 'application/x-ndjson',
      })
      const url = URL.createObjectURL(blob)
      const anchor = document.createElement('a')
      anchor.href = url
      anchor.download = `${target}-sample.jsonl`
      anchor.click()
      URL.revokeObjectURL(url)
    } catch (exception) {
      toast('danger', exception instanceof ApiError ? exception.message : t('errors.unknown'))
    }
  }

  async function uploadChunked(versionId: Uuid, target: File) {
    const totalChunks = Math.max(1, Math.ceil(target.size / CHUNK_SIZE))
    if (totalChunks === 1) {
      const formData = new FormData()
      formData.append('file', target)
      formData.append('role', 'raw')
      await api.upload<DatasetFile>(`/v1/dataset-versions/${versionId}/files`, formData)
      setProgress(100)
      return
    }
    const upload = await api.post<{ id: Uuid }>(`/v1/dataset-versions/${versionId}/uploads`, {
      filename: target.name,
      role: 'raw',
      total_chunks: totalChunks,
      total_size_bytes: target.size,
    })
    for (let index = 0; index < totalChunks; index += 1) {
      const chunk = target.slice(index * CHUNK_SIZE, (index + 1) * CHUNK_SIZE)
      const formData = new FormData()
      formData.append('file', chunk, target.name)
      await api.upload(
        `/v1/dataset-versions/${versionId}/uploads/${upload.id}/chunks/${index + 1}`,
        formData,
        'PUT',
      )
      setProgress(Math.round(((index + 1) / totalChunks) * 100))
    }
    await api.post(`/v1/dataset-versions/${versionId}/uploads/${upload.id}/complete`)
  }

  async function handleSubmit() {
    if (!projectId || !file || !selectedFormat) return
    setBusy(true)
    setError(null)
    setProgress(0)
    let createdId: Uuid | null = null
    try {
      const dataset = await api.post<{ id: Uuid; latest_version: DatasetVersion }>('/v1/datasets', {
        project_id: projectId,
        name,
        description: description || null,
        modality: selectedFormat.modality,
        task_type: selectedFormat.task_type,
        dataset_format: selectedFormat.format,
        license: license || null,
        classification,
        retention_note: retentionNote || null,
        deidentified,
        tags: [],
      })
      createdId = dataset.id
      const versionId = dataset.latest_version.id
      await uploadChunked(versionId, file)
      await api.post(`/v1/dataset-versions/${versionId}/validate`, {
        split_config: {
          train_ratio: trainRatio,
          validation_ratio: validationRatio,
          test_ratio: testRatio,
          seed,
          stratify_by: stratify && format === 'text-classification' ? 'label' : null,
          group_by: stratify && format === 'asr-manifest' ? 'speaker_id' : null,
        },
        leakage_threshold: 0.8,
      })
      toast('ok', t('datasets.created'), t('datasets.validationStarted'))
      navigate(`/app/datasets/${dataset.id}`)
    } catch (exception) {
      const message = exception instanceof ApiError ? exception.message : t('errors.unknown')
      if (createdId) {
        // The dataset record was created but the upload or validation failed. Staying
        // in the form and retrying would request a second record with the same name,
        // and the server would reject it with `dataset_name_taken`: the user was stuck.
        // The file is re-uploaded and validated in the Files tab of the empty version.
        toast('danger', t('datasets.createdUploadFailed'), message)
        navigate(`/app/datasets/${createdId}?tab=files`)
        return
      }
      setError(message)
    } finally {
      setBusy(false)
      setProgress(null)
    }
  }

  const ratioInput = (value: number, onChange: (next: number) => void) => (
    <Input
      type="number"
      step="0.05"
      min="0"
      max="1"
      value={value}
      aria-invalid={!ratiosValid}
      onChange={(event) => onChange(Number(event.target.value))}
    />
  )

  return (
    <>
      <PageHeader
        title={t('datasets.create')}
        description={t('datasets.subtitle')}
        actions={
          <Link to="/app/datasets">
            <Button size="sm" variant="ghost">
              <ArrowLeft className="h-3.5 w-3.5" />
              {t('app.back')}
            </Button>
          </Link>
        }
      />
      <PageBody className="mx-auto max-w-4xl space-y-4">
        {!projectId && <Alert tone="warn">{t('projects.emptyBody')}</Alert>}

        <Panel>
          <PanelHeader
            title={t('trainingForm.dataset.fileTitle')}
            description={t('trainingForm.dataset.fileDescription')}
          />
          <PanelBody>
            <FormatDetector
              file={file}
              onFile={handleFile}
              detection={detection}
              onDetection={handleDetection}
              uploadProgress={busy ? progress : null}
            />
          </PanelBody>
        </Panel>

        <Panel>
          <PanelHeader
            title={t('trainingForm.dataset.formatTitle')}
            description={t('trainingForm.dataset.formatDescription')}
          />
          <PanelBody className="space-y-3">
            <Field label={t('datasets.format')} hint={t('datasets.formatHint')} required>
              <Select
                value={format}
                disabled={formatsLoading || formats.length === 0}
                onChange={(event) => {
                  setFormat(event.target.value)
                  setFormatTouched(true)
                }}
              >
                <option value="">{t('trainingForm.dataset.formatPlaceholder')}</option>
                {/* Template names are in the UI language: the server name is ASCII Turkish
                    (the English UI showed "Metin Siniflandirma"). */}
                {formats.map((option) => (
                  <option key={option.format} value={option.format}>
                    {option.templates.length
                      ? `${option.format} · ${option.templates.map(templateName).join(', ')}`
                      : option.format}
                  </option>
                ))}
              </Select>
            </Field>
            {detection?.detected && format && format !== detection.detected && (
              <Alert tone="warn">
                {t('trainingForm.dataset.formatMismatch', {
                  selected: format,
                  detected: detection.detected,
                })}
              </Alert>
            )}
            {selectedFormat && (
              <div className="space-y-2 rounded-panel border border-line bg-surface-sunken p-3">
                <div className="flex flex-wrap items-center gap-1.5">
                  <span className="label-caps">{t('trainingForm.dataset.requiredKeys')}</span>
                  {selectedFormat.required_keys.map((key) => (
                    <Badge key={key} tone="outline">
                      <code className="font-mono">{key}</code>
                    </Badge>
                  ))}
                </div>
                <p className="label-caps">{t('trainingForm.dataset.example')}</p>
                <code className="block break-all font-mono text-2xs text-ink-muted">
                  {selectedFormat.example}
                </code>
                <div className="flex flex-wrap items-center gap-2 pt-1">
                  {selectedFormat.sample_available ? (
                    <Button
                      size="sm"
                      variant="secondary"
                      onClick={() => void downloadSample(selectedFormat.format)}
                    >
                      <Download className="h-3.5 w-3.5" aria-hidden />
                      {t('trainingForm.dataset.downloadSample')}
                    </Button>
                  ) : (
                    <span className="text-2xs text-ink-faint">
                      {t('trainingForm.dataset.noSample')}
                    </span>
                  )}
                  {MEDIA_FORMATS.has(selectedFormat.format) && (
                    <span className="text-2xs text-ink-faint">
                      {t('trainingForm.dataset.sampleMediaNote')}
                    </span>
                  )}
                </div>
              </div>
            )}
          </PanelBody>
        </Panel>

        <Panel>
          <PanelHeader title={t('trainingForm.dataset.detailsTitle')} />
          <PanelBody className="grid gap-4 sm:grid-cols-2">
            <Field label={t('datasets.name')} required className="sm:col-span-2">
              <Input
                value={name}
                onChange={(event) => {
                  setName(event.target.value)
                  setNameTouched(true)
                }}
              />
            </Field>
            <Field label={t('datasets.description')} className="sm:col-span-2">
              <Textarea
                value={description}
                onChange={(event) => setDescription(event.target.value)}
                rows={2}
                className="font-sans text-sm"
              />
            </Field>
            <Field
              label={t('datasets.classification')}
              hint={t('datasets.classificationHint')}
              required
            >
              <Select
                value={classification}
                onChange={(event) => setClassification(event.target.value)}
              >
                {(['public', 'internal', 'confidential', 'restricted'] as const).map((value) => (
                  <option key={value} value={value}>
                    {t(`datasets.classifications.${value}`)}
                  </option>
                ))}
              </Select>
            </Field>
            <Field label={t('datasets.license')}>
              <Input value={license} onChange={(event) => setLicense(event.target.value)} />
            </Field>
            <Field label={t('datasets.retentionNote')} className="sm:col-span-2">
              <Input
                value={retentionNote}
                onChange={(event) => setRetentionNote(event.target.value)}
              />
            </Field>
            <div className="sm:col-span-2">
              <Checkbox
                checked={deidentified}
                onChange={(event) => setDeidentified(event.target.checked)}
                label={t('datasets.deidentified')}
              />
              <p className="mt-1 text-2xs text-ink-faint">{t('datasets.deidentifiedHint')}</p>
            </div>
          </PanelBody>
        </Panel>

        <Panel>
          <PanelHeader
            title={t('trainingForm.dataset.splitTitle')}
            description={t('trainingForm.dataset.splitHint')}
          />
          <PanelBody className="grid gap-4 sm:grid-cols-4">
            <Field label={t('datasets.trainRatio')}>{ratioInput(trainRatio, setTrainRatio)}</Field>
            <Field label={t('datasets.validationRatio')}>
              {ratioInput(validationRatio, setValidationRatio)}
            </Field>
            <Field label={t('datasets.testRatio')}>{ratioInput(testRatio, setTestRatio)}</Field>
            <Field label={t('datasets.seed')}>
              <Input
                type="number"
                value={seed}
                onChange={(event) => setSeed(Number(event.target.value))}
              />
            </Field>
            <div className="space-y-2 sm:col-span-4">
              <p
                role="status"
                aria-live="polite"
                data-testid="split-sum"
                className={cn('font-mono text-xs', ratiosValid ? 'text-ok' : 'text-danger')}
              >
                {ratiosValid
                  ? t('trainingForm.dataset.splitSum', { sum: formatDecimal(ratioSum, 2) })
                  : t('trainingForm.dataset.splitSumInvalid', {
                      sum: formatDecimal(ratioSum, 2),
                    })}
              </p>
              {stratifyField && (
                <>
                  <Checkbox
                    checked={stratify}
                    onChange={(event) => setStratify(event.target.checked)}
                    label={
                      stratifyField === 'label'
                        ? t('trainingForm.dataset.stratifyLabel')
                        : t('trainingForm.dataset.groupBySpeaker')
                    }
                  />
                  <p className="text-2xs text-ink-faint">
                    {stratifyField === 'label'
                      ? t('trainingForm.dataset.stratifyHint')
                      : t('trainingForm.dataset.groupHint')}
                  </p>
                </>
              )}
            </div>
          </PanelBody>
        </Panel>

        {/* The rejection shows above the pressed button, not at the top of the long form. */}
        {error && <Alert tone="danger">{error}</Alert>}
        <div className="flex justify-end gap-2 pb-6">
          <Link to="/app/datasets">
            <Button variant="ghost">{t('app.cancel')}</Button>
          </Link>
          <Button variant="primary" disabled={!canSubmit} loading={busy} onClick={handleSubmit}>
            {t('datasets.validate')}
          </Button>
        </div>
      </PageBody>
    </>
  )
}
