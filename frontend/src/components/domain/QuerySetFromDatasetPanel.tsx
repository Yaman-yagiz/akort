import { Database } from 'lucide-react'
import { useState } from 'react'
import { useTranslation } from 'react-i18next'
import {
  Alert,
  Button,
  Field,
  Input,
  NumberField,
  Panel,
  PanelBody,
  PanelHeader,
  Select,
  toast,
} from '@/components/ui'
import { useCreateRagQuerySetFromDataset, useDatasetVersions, useDatasets } from '@/hooks/queries'
import { ApiError } from '@/lib/api'
import { formatNumber } from '@/lib/format'
import type { RagQuerySetBuildStats, Uuid } from '@/lib/types'

const SPLITS = ['test', 'validation', 'train'] as const

/**
 * Builds the query set from a question-answer dataset: relevance comes from the
 * question's source text (e.g. the `context` column of the law dataset). Preparing
 * relevance labels by hand was the most laborious step of RAG.
 */
export function QuerySetFromDatasetPanel({
  corpusId,
  projectId,
}: {
  corpusId: Uuid | undefined
  projectId: Uuid | undefined
}) {
  const { t } = useTranslation()
  const { data: datasets } = useDatasets({ project_id: projectId, limit: 100 })
  const [datasetId, setDatasetId] = useState('')
  const { data: versions } = useDatasetVersions(datasetId || undefined)
  const readyVersions = (versions ?? []).filter((version) => version.status === 'ready')
  const [versionId, setVersionId] = useState('')
  const [name, setName] = useState('')
  const [split, setSplit] = useState<string>('test')
  const [queryField, setQueryField] = useState('instruction')
  const [sourceField, setSourceField] = useState('context')
  const [referenceField, setReferenceField] = useState('output')
  const [limit, setLimit] = useState(2000)
  const [stats, setStats] = useState<RagQuerySetBuildStats | null>(null)
  const [error, setError] = useState<string | null>(null)
  const build = useCreateRagQuerySetFromDataset(corpusId)

  const statLine = (value: RagQuerySetBuildStats) =>
    t('rag.fromDatasetStats', {
      rows: formatNumber(value.rows),
      matched: formatNumber(value.matched),
      unmatched: formatNumber(value.unmatched),
      empty: formatNumber(value.empty),
      used: formatNumber(value.used),
      documents: formatNumber(value.documents),
    })

  return (
    <Panel>
      <PanelHeader title={t('rag.fromDataset')} description={t('rag.fromDatasetHint')} />
      <PanelBody className="space-y-3">
        <div className="grid gap-3 sm:grid-cols-2">
          <Field label={t('datasets.title')}>
            <Select
              value={datasetId}
              onChange={(event) => {
                setDatasetId(event.target.value)
                setVersionId('')
              }}
              aria-label={t('datasets.title')}
            >
              <option value="">—</option>
              {datasets?.items?.map((item) => (
                <option key={item.id} value={item.id}>
                  {item.name}
                </option>
              ))}
            </Select>
          </Field>
          <Field label={t('rag.sourceVersion')}>
            <Select
              value={versionId}
              onChange={(event) => setVersionId(event.target.value)}
              aria-label={t('rag.sourceVersion')}
            >
              <option value="">—</option>
              {readyVersions.map((version) => (
                <option key={version.id} value={version.id}>
                  v{version.version_no} · {formatNumber(version.row_count)}
                </option>
              ))}
            </Select>
          </Field>
          <Field label={t('rag.fromDatasetSplit')} hint={t('rag.fromDatasetSplitHint')}>
            <Select
              value={split}
              onChange={(event) => setSplit(event.target.value)}
              aria-label={t('rag.fromDatasetSplit')}
            >
              {SPLITS.map((value) => (
                <option key={value} value={value}>
                  {value}
                </option>
              ))}
              <option value="">{t('rag.fromDatasetAllSplits')}</option>
            </Select>
          </Field>
          <Field label={t('rag.fromDatasetLimit')}>
            <NumberField
              value={limit}
              onValueChange={setLimit}
              min={1}
              max={2000}
              step={100}
              aria-label={t('rag.fromDatasetLimit')}
            />
          </Field>
          <Field label={t('rag.queryField')} required>
            <Input value={queryField} onChange={(event) => setQueryField(event.target.value)} />
          </Field>
          <Field label={t('rag.sourceField')} required>
            <Input value={sourceField} onChange={(event) => setSourceField(event.target.value)} />
          </Field>
          <Field label={t('rag.referenceField')}>
            <Input
              value={referenceField}
              onChange={(event) => setReferenceField(event.target.value)}
            />
          </Field>
          <Field label={t('rag.querySetName')} required>
            <Input value={name} onChange={(event) => setName(event.target.value)} />
          </Field>
        </div>
        {error && <Alert tone="danger">{error}</Alert>}
        {stats && <p className="text-2xs text-ink-muted">{statLine(stats)}</p>}
        <Button
          variant="primary"
          disabled={
            !corpusId || !versionId || !name.trim() || !queryField.trim() || !sourceField.trim()
          }
          loading={build.isPending}
          onClick={async () => {
            setError(null)
            setStats(null)
            try {
              const result = await build.mutateAsync({
                name: name.trim(),
                dataset_version_id: versionId,
                split: split || null,
                query_field: queryField.trim(),
                source_field: sourceField.trim(),
                reference_field: referenceField.trim() || null,
                limit,
              })
              setStats(result.stats)
              setName('')
              toast(
                'ok',
                t('rag.fromDatasetCreated', { used: formatNumber(result.stats.used) }),
                statLine(result.stats),
              )
            } catch (exception) {
              if (exception instanceof ApiError) {
                const detail = exception.detail as Partial<RagQuerySetBuildStats>
                setError(exception.message)
                if (typeof detail?.rows === 'number') setStats(detail as RagQuerySetBuildStats)
              } else {
                setError(t('errors.unknown'))
              }
            }
          }}
        >
          <Database className="h-3.5 w-3.5" aria-hidden />
          {t('rag.fromDataset')}
        </Button>
      </PanelBody>
    </Panel>
  )
}
