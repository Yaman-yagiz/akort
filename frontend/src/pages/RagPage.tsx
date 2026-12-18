import {
  ArrowRight,
  Database,
  Layers,
  ListChecks,
  Play,
  Search,
  Trash2,
  XCircle,
} from 'lucide-react'
import { useMemo, useState } from 'react'
import { useTranslation } from 'react-i18next'
import { useQueryClient } from '@tanstack/react-query'
import { ConfirmActionDialog, ConfirmDeleteDialog } from '@/components/domain/ConfirmDialog'
import { FailureDetails } from '@/components/domain/FailureDetails'
import { PageBody, PageHeader } from '@/components/layout/AppShell'
import { QuerySetFromDatasetPanel } from '@/components/domain/QuerySetFromDatasetPanel'
import {
  Alert,
  Badge,
  Button,
  EmptyState,
  Field,
  Input,
  LoadingPanel,
  NumberField,
  Panel,
  PanelBody,
  PanelHeader,
  Select,
  Switch,
  Tabs,
  Textarea,
  toast,
} from '@/components/ui'
import { DataTable, KeyValue, type Column } from '@/components/ui/table'
import {
  useBaseModels,
  useCancelRagJob,
  useCompareRagEvaluations,
  useCreateRagCorpus,
  useCreateRagEvaluation,
  useCreateRagIndex,
  useCreateRagQuerySet,
  useDatasetVersions,
  useDatasets,
  useInferenceSessions,
  useModels,
  useRagChunkPreview,
  useRagChunksByOrdinal,
  useRagEvaluation,
  useRagCorpora,
  useRagEvaluations,
  useRagIndexes,
  useRagQuerySets,
  useRegistry,
} from '@/hooks/queries'
import { ApiError, api } from '@/lib/api'
import { useAuthStore } from '@/store/auth'
import { formatDateTime, formatNumber, formatPercent } from '@/lib/format'
import { cn } from '@/lib/utils'
import { useUiStore } from '@/store/ui'
import type {
  RagAnswerMetrics,
  RagChunkPreview,
  RagComparison,
  RagEvaluation,
  RagIndex,
  Uuid,
} from '@/lib/types'

/**
 * The index's embedding info (`rag_runner.embedding_info_from_meta`): HOW the
 * vectors were produced. Empty dict = not measured (index built before this
 * feature or not built yet).
 */
interface EmbeddingInfo {
  prefix_policy?: string | null
  passage_prefix?: string | null
  query_prefix?: string | null
  max_seq_length?: number | null
  chunk_count?: number | null
  truncated_chunk_count?: number | null
  truncated_ratio?: number | null
  token_count_max?: number | null
  seen_fraction_mean?: number | null
}

type IndexWithInfo = RagIndex & { embedding_info?: EmbeddingInfo | null }

/** Extra preview fields this page reads (server response). */
type PreviewWithDetails = RagChunkPreview & {
  effective_overlap_min?: number
  overlap_effective_ratio?: number
  warning_details?: Array<{ code: string; message: string }>
}

/** The table header is @10; but only the RETRIEVED ranks are measured (k <= top_k). */
const HEADLINE_K = 10
const METRIC_KEY = /^([a-z_]+)@(\d+)$/
const COMPARE_ORDER = ['recall', 'ndcg', 'mrr'] as const
/** Answer scores compared in an end-to-end measurement (server: ANSWER_COMPARED). */
const ANSWER_COMPARED = [
  'answer_rouge_l_normalized',
  'answer_exact_match_normalized',
  'answer_rouge_l',
  'answer_exact_match',
] as const

/** Warnings (yellow); the others are errors that break the corpus (red). */
const PREVIEW_WARN_ONLY = new Set([
  'overlap_over_half',
  'overlap_ineffective',
  'overlap_clamped_by_context',
  'context_dominates',
  'text_field_missing_in_some_rows',
])

function headlineK(topK: number): number {
  return Math.min(HEADLINE_K, Math.max(1, topK))
}

/**
 * Comparison rows: recall at every measured k, nDCG and MRR at the header
 * k. The list used to be fixed at @10; with top_k 5, @10 was never measured,
 * so rows were silently missing (BUG-rag-15).
 */
function comparisonRows(comparison: RagComparison): { keys: string[]; k: number | null } {
  const byName = new Map<string, number[]>()
  for (const key of Object.keys(comparison.comparison)) {
    const match = METRIC_KEY.exec(key)
    if (!match) continue
    byName.set(match[1]!, [...(byName.get(match[1]!) ?? []), Number(match[2])])
  }
  const recallKs = [...(byName.get('recall') ?? [])].sort((a, b) => a - b)
  const withinHeadline = recallKs.filter((k) => k <= HEADLINE_K)
  const k = withinHeadline.at(-1) ?? recallKs.at(-1) ?? null
  const keys = [
    ...recallKs.map((value) => `recall@${value}`),
    ...(k === null ? [] : COMPARE_ORDER.slice(1).map((name) => `${name}@${k}`)),
    // If both measurements are end-to-end, the answer scores are compared too.
    ...ANSWER_COMPARED,
  ].filter((key) => comparison.comparison[key])
  return { keys, k }
}

function StatusBadge({ status }: { status: string }) {
  const { t } = useTranslation()
  const tone =
    status === 'ready' || status === 'completed'
      ? 'ok'
      : status === 'failed'
        ? 'danger'
        : status === 'running'
          ? 'signal'
          : 'neutral'
  return <Badge tone={tone}>{t(`rag.statuses.${status}`, { defaultValue: status })}</Badge>
}

const ACTIVE_RAG_STATUSES = new Set(['pending', 'queued', 'running'])

/** Status, the device it runs on and (while running) the cancel button. */
function JobStatusCell({
  status,
  device,
  cancelRequested,
  onCancel,
}: {
  status: string
  device?: string | null
  cancelRequested: boolean
  /** If not given (no permission), the cancel button is not shown. */
  onCancel?: () => void
}) {
  const { t } = useTranslation()
  const active = ACTIVE_RAG_STATUSES.has(status)
  return (
    <span className="inline-flex flex-wrap items-center gap-1.5">
      <StatusBadge status={status} />
      {device && (
        <span className="text-2xs text-ink-muted" title={t('rag.deviceHint')}>
          {t(`rag.devices.${device}`, { defaultValue: device })}
        </span>
      )}
      {active &&
        onCancel &&
        (cancelRequested ? (
          <span className="text-2xs text-ink-muted">{t('rag.cancelPending')}</span>
        ) : (
          <Button
            size="sm"
            variant="ghost"
            onClick={(event) => {
              // A row click opens/closes the details; the cancel button must not trigger it
              // (the row's panel used to open together with the cancel dialog).
              event.stopPropagation()
              onCancel()
            }}
            aria-label={t('rag.cancel')}
          >
            <XCircle className="h-3.5 w-3.5" />
            {t('rag.cancel')}
          </Button>
        ))}
    </span>
  )
}

/**
 * The header metric in the evaluation table. With top_k below 10, @10 is
 * not measured: writing 0.000 would read as "found nothing". The largest
 * measured k (= top_k) is shown with a "top_k=5 ile olculdu" note; if there
 * is no value at all, it says "olculmedi".
 */
function HeadlineMetric({ row, name }: { row: RagEvaluation; name: 'recall' | 'ndcg' }) {
  const { t } = useTranslation()
  const k = headlineK(row.top_k)
  const value = row.results_json?.[`${name}@${k}`]
  if (typeof value !== 'number') {
    return (
      <span className="text-ink-faint" title={t('rag.notMeasured')}>
        —<span className="sr-only">{t('rag.notMeasured')}</span>
      </span>
    )
  }
  return (
    <span className="inline-flex flex-col items-end">
      <span>{value.toFixed(3)}</span>
      {k !== HEADLINE_K && (
        <span className="text-2xs text-ink-faint">{t('rag.measuredAtK', { k })}</span>
      )}
    </span>
  )
}

/** Answer score in the table: normalized ROUGE-L, the raw value in old measurements. */
function headlineAnswerScore(answers: RagAnswerMetrics | null): string {
  const value = answers?.answer_rouge_l_normalized ?? answers?.answer_rouge_l
  return typeof value === 'number' ? value.toFixed(3) : '—'
}

/** Answer block of an end-to-end measurement (`results_json.answers`); null if missing. */
function answersOf(row: Pick<RagEvaluation, 'results_json'>): RagAnswerMetrics | null {
  const answers = row.results_json?.answers
  return answers && typeof answers === 'object' ? answers : null
}

/** Answer quality: score of queries with references, latency, number of unanswered queries. */
export function AnswerMetricsPanel({ answers }: { answers: RagAnswerMetrics }) {
  const { t } = useTranslation()
  const score = (value: number | null) => (value === null ? '—' : value.toFixed(3))
  const ms = (value: number | null) => (value === null ? '—' : formatNumber(Math.round(value)))
  return (
    <Panel data-testid="rag-answers">
      <PanelHeader
        title={t('rag.answers.title')}
        description={
          answers.context_top_n === 0
            ? t('rag.answers.descriptionClosedBook', {
                scored: answers.scored,
                queries: answers.queries,
                model: answers.model,
              })
            : t('rag.answers.description', {
                scored: answers.scored,
                queries: answers.queries,
                model: answers.model,
                topN: answers.context_top_n,
              })
        }
      />
      <PanelBody>
        <KeyValue
          columns={3}
          items={[
            {
              label: t('rag.answers.rougeLNormalized'),
              value: score(answers.answer_rouge_l_normalized ?? null),
            },
            {
              label: t('rag.answers.exactMatchNormalized'),
              value: score(answers.answer_exact_match_normalized ?? null),
            },
            { label: t('rag.answers.failed'), value: formatNumber(answers.failed) },
            { label: t('rag.answers.rougeL'), value: score(answers.answer_rouge_l) },
            { label: t('rag.answers.exactMatch'), value: score(answers.answer_exact_match) },
            { label: t('rag.answers.latencyP50'), value: ms(answers.latency_ms_p50) },
            { label: t('rag.answers.latencyP95'), value: ms(answers.latency_ms_p95) },
            {
              label: t('rag.answers.tokens'),
              value:
                answers.completion_tokens_mean === null
                  ? '—'
                  : formatNumber(Math.round(answers.completion_tokens_mean)),
            },
            ...(answers.support_mean !== undefined
              ? [
                  {
                    label: t('rag.answers.support'),
                    value: score(answers.support_mean ?? null),
                  },
                  {
                    label: t('rag.answers.unsupportedNumbers'),
                    value: `${formatNumber(answers.answers_with_unsupported_numbers ?? 0)} / ${formatNumber(answers.answered)}`,
                  },
                ]
              : []),
          ]}
        />
        {answers.support_mean !== undefined && (
          <p className="mt-2 text-2xs leading-relaxed text-ink-faint">
            {answers.context_top_n === 0
              ? t('rag.answers.groundingHintClosedBook', { count: answers.grounding_sources ?? 5 })
              : t('rag.answers.groundingHint')}
          </p>
        )}
      </PanelBody>
    </Panel>
  )
}

/** The index's embedding info: model, dimension, normalize, prefix policy, truncation. */
function EmbeddingInfoPanel({ index, onClose }: { index: IndexWithInfo; onClose: () => void }) {
  const { t } = useTranslation()
  const info = index.embedding_info ?? {}
  const measured = Object.keys(info).length > 0
  const notMeasured = <span className="text-ink-faint">{t('rag.notMeasured')}</span>
  const prefix = (value: string | null | undefined) =>
    value ? <code className="font-mono text-2xs">{JSON.stringify(value)}</code> : t('rag.noPrefix')
  const truncated =
    typeof info.truncated_chunk_count === 'number'
      ? t('rag.embedding.truncatedValue', {
          truncated: formatNumber(info.truncated_chunk_count),
          total: formatNumber(info.chunk_count ?? index.embedded_count),
          percent: formatPercent(info.truncated_ratio ?? 0, 1),
        })
      : null
  return (
    <Panel data-testid="embedding-info">
      <PanelHeader
        title={t('rag.embedding.title', { label: index.label })}
        description={t('rag.embedding.description')}
        actions={
          <Button size="sm" variant="ghost" onClick={onClose}>
            {t('app.close')}
          </Button>
        }
      />
      <PanelBody className="space-y-3">
        {!measured && <Alert tone="info">{t('rag.embedding.notRecorded')}</Alert>}
        <KeyValue
          columns={2}
          items={[
            {
              label: t('rag.model'),
              value: <span className="font-mono text-2xs">{index.model_ref}</span>,
            },
            { label: t('rag.dimensions'), value: formatNumber(index.dimensions) },
            {
              label: t('rag.embedding.normalized'),
              value: index.normalized ? t('app.yes') : t('app.no'),
            },
            {
              label: t('rag.embedding.prefixPolicy'),
              value: info.prefix_policy
                ? t(`rag.embedding.prefixPolicies.${info.prefix_policy === 'e5' ? 'e5' : 'none'}`)
                : notMeasured,
            },
            {
              label: t('rag.embedding.passagePrefix'),
              value: measured ? prefix(info.passage_prefix) : notMeasured,
            },
            {
              label: t('rag.embedding.queryPrefix'),
              value: measured ? prefix(info.query_prefix) : notMeasured,
            },
            {
              label: t('rag.embedding.maxSeqLength'),
              value:
                typeof info.max_seq_length === 'number'
                  ? formatNumber(info.max_seq_length)
                  : notMeasured,
            },
            { label: t('rag.embedding.truncated'), value: truncated ?? notMeasured },
            {
              label: t('rag.embedding.seenFraction'),
              value:
                typeof info.seen_fraction_mean === 'number'
                  ? formatPercent(info.seen_fraction_mean, 0)
                  : notMeasured,
            },
          ]}
        />
        {(info.truncated_chunk_count ?? 0) > 0 && (
          <Alert tone="warn">{t('rag.embedding.truncatedWarning')}</Alert>
        )}
      </PanelBody>
    </Panel>
  )
}

export default function RagPage() {
  const { t } = useTranslation()
  const projectId = useUiStore((state) => state.activeProjectId)
  const [tab, setTab] = useState('corpus')
  const [corpusId, setCorpusId] = useState<Uuid | ''>('')
  const [error, setError] = useState<string | null>(null)

  const { data: corpora, isLoading } = useRagCorpora(projectId)
  const activeCorpusId = (corpusId || corpora?.items?.[0]?.id || '') as Uuid | ''
  const activeCorpus = corpora?.items?.find((item) => item.id === activeCorpusId)
  // Deleting a corpus deletes data: `dataset:delete` (maintainer, owner, admin).
  const canDeleteCorpus = useAuthStore((state) => state.can('dataset:delete', projectId))
  // Corpus, index, query set, evaluation and cancel need `rag:run` (contributor and up).
  const canRun = useAuthStore((state) => state.can('rag:run', projectId))
  const queryClient = useQueryClient()
  const [deleteOpen, setDeleteOpen] = useState(false)
  const [deleting, setDeleting] = useState(false)

  /** The corpus and its chunks, indexes, embeddings and evaluations are deleted permanently. */
  async function deleteCorpus(confirmName: string, reason: string) {
    if (!activeCorpus) return
    setDeleting(true)
    try {
      await api.delete(`/v1/rag/corpora/${activeCorpus.id}`, {
        confirm_name: confirmName,
        reason: reason || null,
      })
      toast('ok', t('rag.corpusDeleted', { name: activeCorpus.name }))
      setDeleteOpen(false)
      setCorpusId('')
      await queryClient.invalidateQueries({ queryKey: ['rag'] })
    } catch (exception) {
      toast('danger', exception instanceof ApiError ? exception.message : t('errors.unknown'))
    } finally {
      setDeleting(false)
    }
  }

  const { data: indexes } = useRagIndexes(activeCorpusId || undefined)
  const { data: querySets } = useRagQuerySets(activeCorpusId || undefined)
  const { data: evaluations } = useRagEvaluations(projectId)

  // --- Corpus creation ---
  const { data: datasets } = useDatasets({ project_id: projectId ?? undefined, limit: 100 })
  const [datasetId, setDatasetId] = useState('')
  const { data: versions } = useDatasetVersions(datasetId || undefined)
  const readyVersions = (versions ?? []).filter((version) => version.status === 'ready')
  const [versionId, setVersionId] = useState('')
  const [corpusName, setCorpusName] = useState('')
  const [textField, setTextField] = useState('text')
  const [chunkSize, setChunkSize] = useState(512)
  const [chunkOverlap, setChunkOverlap] = useState(64)
  // A chunk taken on its own loses which document it came from.
  // Measured: in the security corpus 51% of chunks lost their title
  // identity. The fix is NOT free: when the same prefix repeats over many
  // chunks the embeddings converge, so the default is OFF.
  const [contextFromHeading, setContextFromHeading] = useState(false)
  const [contextFieldsText, setContextFieldsText] = useState('')
  const contextFields = contextFieldsText
    .split(',')
    .map((field) => field.trim())
    .filter(Boolean)
  const createCorpus = useCreateRagCorpus()
  const previewQuery = useRagChunkPreview({
    project_id: projectId,
    dataset_version_id: versionId,
    text_field: textField.trim(),
    chunk_size: chunkSize,
    chunk_overlap: chunkOverlap,
    context_fields: contextFields,
    context_from_heading: contextFromHeading,
  })
  const preview = previewQuery.data as PreviewWithDetails | undefined

  // --- Index ---
  const [indexLabel, setIndexLabel] = useState('')
  const [modelRef, setModelRef] = useState('sentence-transformers/all-MiniLM-L6-v2')
  // Index model: a catalog embedding model (`base:<id>`), an embedding version
  // trained in this project (`version:<id>`) or a hand-typed Hub ID (`hub`). Only
  // a hand-typed ID used to be possible; catalog and version were API-only.
  const [indexSource, setIndexSource] = useState('hub')
  const createIndex = useCreateRagIndex(activeCorpusId || undefined)
  const [infoIndexId, setInfoIndexId] = useState<Uuid | ''>('')
  const infoIndex = (indexes as IndexWithInfo[] | undefined)?.find(
    (index) => index.id === infoIndexId,
  )

  // --- Query set ---
  const [querySetName, setQuerySetName] = useState('')
  const [queriesText, setQueriesText] = useState(
    '[\n  {"query": "ssh kaba kuvvet", "relevant_chunk_ordinals": [0]}\n]',
  )
  const createQuerySet = useCreateRagQuerySet(activeCorpusId || undefined)

  // --- Evaluation ---
  const [evalIndexId, setEvalIndexId] = useState('')
  const [evalQuerySetId, setEvalQuerySetId] = useState('')
  const [topK, setTopK] = useState(10)
  // Semantic search alone loses on code/number queries, while keyword search
  // misses synonyms. Which one is better DEPENDS on the corpus; the option
  // is left open and measured.
  const [retrievalMode, setRetrievalMode] = useState('vector')
  // Reranker: a catalog model (`hub:<hf_id>`) or a version trained in this
  // project (`version:<id>`). It used to be API-only.
  const [reranker, setReranker] = useState('')
  const [rerankTopN, setRerankTopN] = useState(30)
  const { data: baseModelPage } = useBaseModels({ modality: 'text', limit: 100 })
  const catalogRerankers = (baseModelPage?.items ?? []).filter((model) =>
    model.task_types.includes('reranking'),
  )
  const { data: modelPage } = useModels({ project_id: projectId ?? undefined, limit: 200 })
  const { data: registryPage } = useRegistry({
    project_id: projectId ?? undefined,
    include_mock: false,
    limit: 200,
  })
  const rerankerModels = new Map(
    (modelPage?.items ?? [])
      .filter((model) => model.task_type === 'reranking')
      .map((model) => [model.id, model.name]),
  )
  const versionRerankers = (registryPage?.items ?? []).filter(
    (version) => version.status !== 'archived' && rerankerModels.has(version.fine_tuned_model_id),
  )
  const catalogEmbedders = (baseModelPage?.items ?? []).filter((model) =>
    model.task_types.includes('embedding'),
  )
  const embeddingModels = new Map(
    (modelPage?.items ?? [])
      .filter((model) => model.task_type === 'embedding')
      .map((model) => [model.id, model.name]),
  )
  const versionEmbedders = (registryPage?.items ?? []).filter(
    (version) => version.status !== 'archived' && embeddingModels.has(version.fine_tuned_model_id),
  )
  const indexModelBody = indexSource.startsWith('base:')
    ? { base_model_id: indexSource.slice(5) }
    : indexSource.startsWith('version:')
      ? { model_version_id: indexSource.slice(8) }
      : { model_ref: modelRef.trim() }
  const rerankerBody = reranker.startsWith('hub:')
    ? { reranker_model_ref: reranker.slice(4), rerank_top_n: Math.max(rerankTopN, topK) }
    : reranker.startsWith('version:')
      ? {
          reranker_model_version_id: reranker.slice(8),
          rerank_top_n: Math.max(rerankTopN, topK),
        }
      : {}
  const createEvaluation = useCreateRagEvaluation()
  // End-to-end: an inference session generates an answer from the retrieved chunks.
  const { data: sessionPage } = useInferenceSessions(projectId)
  // Answer-generating session: an embedding / reranking (pooling) session does not generate text.
  const readySessions = (Array.isArray(sessionPage?.items) ? sessionPage.items : []).filter(
    (row) => row.status === 'ready' && row.engine !== 'pooling',
  )
  const [answerSessionId, setAnswerSessionId] = useState('')
  const [contextTopN, setContextTopN] = useState(5)
  const [answerMaxTokens, setAnswerMaxTokens] = useState(256)
  const [systemPrompt, setSystemPrompt] = useState('')

  // --- Evaluation breakdown ---
  // Per-query results were already computed and stored (`per_query_json`)
  // but shown nowhere: only the average metrics were left, and which query
  // missed and why could not be seen.
  const [detailId, setDetailId] = useState<Uuid | ''>('')
  const [queryIndex, setQueryIndex] = useState(0)
  const { data: detail } = useRagEvaluation(detailId || undefined)
  const activeQuery = detail?.per_query_json?.[queryIndex]
  // The evaluation's OWN corpus is used: the active corpus selected in the
  // UI may be another corpus, and then the rank numbers would point to a
  // different text.
  const { data: queryChunks } = useRagChunksByOrdinal(
    detail?.corpus_id ?? undefined,
    activeQuery ? [...new Set([...activeQuery.retrieved, ...activeQuery.relevant])] : [],
  )
  const chunkText = (ordinal: number) =>
    (queryChunks ?? []).find((chunk) => chunk.ordinal === ordinal)?.text ?? ''

  // --- Comparison ---
  const [baselineId, setBaselineId] = useState('')
  const [candidateId, setCandidateId] = useState('')
  const [comparison, setComparison] = useState<RagComparison | null>(null)
  const compare = useCompareRagEvaluations()
  const compareRows = useMemo(() => (comparison ? comparisonRows(comparison) : null), [comparison])

  const readyIndexes = useMemo(
    () => (indexes ?? []).filter((index) => index.status === 'ready'),
    [indexes],
  )
  const completed = useMemo(
    () => (evaluations ?? []).filter((run) => run.status === 'completed'),
    [evaluations],
  )
  const labelOf = (indexId: Uuid) =>
    (indexes ?? []).find((index) => index.id === indexId)?.label ?? indexId.slice(0, 8)

  function fail(exception: unknown) {
    setError(exception instanceof ApiError ? exception.message : t('errors.unknown'))
  }

  // --- Cancel ---
  const cancelJob = useCancelRagJob()
  const [cancelTarget, setCancelTarget] = useState<{
    kind: 'index' | 'evaluation'
    id: Uuid
  } | null>(null)
  async function confirmCancel() {
    if (!cancelTarget) return
    try {
      await cancelJob.mutateAsync(cancelTarget)
    } catch (exception) {
      fail(exception)
    } finally {
      setCancelTarget(null)
    }
  }

  const indexColumns: Column<RagIndex>[] = [
    { key: 'label', header: t('rag.indexLabel'), cell: (row) => row.label, primary: true },
    {
      key: 'model',
      header: t('rag.model'),
      cell: (row) => <span className="font-mono text-2xs">{row.model_ref}</span>,
    },
    { key: 'dim', header: t('rag.dimensions'), cell: (row) => row.dimensions, align: 'right' },
    {
      key: 'count',
      header: t('rag.embedded'),
      cell: (row) => formatNumber(row.embedded_count),
      align: 'right',
    },
    {
      key: 'status',
      header: t('infrastructure.status'),
      cell: (row) => (
        <JobStatusCell
          status={row.status}
          device={row.device}
          cancelRequested={Boolean(row.cancel_requested_at)}
          onCancel={canRun ? () => setCancelTarget({ kind: 'index', id: row.id }) : undefined}
        />
      ),
    },
  ]

  const evaluationColumns: Column<RagEvaluation>[] = [
    {
      key: 'index',
      header: t('rag.indexLabel'),
      cell: (row) => labelOf(row.index_id),
      primary: true,
    },
    { key: 'k', header: t('rag.topK'), cell: (row) => row.top_k, align: 'right' },
    {
      key: 'mode',
      header: t('rag.retrievalMode'),
      cell: (row) => (
        <span className="flex flex-wrap items-center gap-1">
          <Badge tone={row.retrieval_mode === 'hybrid' ? 'ok' : 'neutral'}>
            {t(`rag.modes.${row.retrieval_mode}` as never)}
          </Badge>
          {row.rerank_top_n ? (
            <Badge tone="signal">{t('rag.reranked', { count: row.rerank_top_n })}</Badge>
          ) : null}
        </span>
      ),
    },
    {
      key: 'recall',
      header: 'recall@10',
      cell: (row) => <HeadlineMetric row={row} name="recall" />,
      align: 'right',
    },
    {
      key: 'ndcg',
      header: 'nDCG@10',
      cell: (row) => <HeadlineMetric row={row} name="ndcg" />,
      align: 'right',
    },
    {
      key: 'answer',
      header: t('rag.answerColumn'),
      align: 'right',
      hideOnMobile: true,
      cell: (row) => {
        const answers = answersOf(row)
        if (!answers && !row.inference_session_id) return <span className="text-ink-faint">—</span>
        return (
          <span className="inline-flex items-center gap-1.5">
            <Badge tone="info">{t('rag.endToEnd')}</Badge>
            <span className="font-mono">{headlineAnswerScore(answers)}</span>
          </span>
        )
      },
    },
    {
      key: 'status',
      header: t('infrastructure.status'),
      cell: (row) => (
        <JobStatusCell
          status={row.status}
          device={row.device}
          cancelRequested={Boolean(row.cancel_requested_at)}
          onCancel={canRun ? () => setCancelTarget({ kind: 'evaluation', id: row.id }) : undefined}
        />
      ),
    },
    {
      key: 'created',
      header: t('audit.timestamp'),
      cell: (row) => <span className="text-2xs">{formatDateTime(row.created_at)}</span>,
      hideOnMobile: true,
    },
  ]

  if (isLoading) return <LoadingPanel rows={8} className="m-6" />

  return (
    <>
      <PageHeader title={t('rag.title')} description={t('rag.subtitle')} />
      <ConfirmActionDialog
        open={cancelTarget !== null}
        onClose={() => setCancelTarget(null)}
        onConfirm={() => void confirmCancel()}
        title={
          cancelTarget?.kind === 'index'
            ? t('rag.cancelIndexTitle')
            : t('rag.cancelEvaluationTitle')
        }
        description={
          cancelTarget?.kind === 'index'
            ? t('rag.cancelIndexDescription')
            : t('rag.cancelEvaluationDescription')
        }
        consequence={t('rag.cancelConsequence')}
        confirmLabel={t('rag.cancel')}
        loading={cancelJob.isPending}
      />
      <PageBody className="space-y-4">
        <Alert tone="info">{t('rag.notServing')}</Alert>
        <p className="max-w-3xl text-xs leading-relaxed text-ink-muted">{t('rag.intro')}</p>
        {error && <Alert tone="danger">{error}</Alert>}

        {(corpora?.items?.length ?? 0) > 0 && (
          <div className="flex flex-wrap items-end gap-2">
            <Field label={t('rag.corpus')} className="min-w-64 flex-1">
              <Select
                value={activeCorpusId}
                onChange={(event) => setCorpusId(event.target.value as Uuid)}
                aria-label={t('rag.corpus')}
              >
                {corpora?.items?.map((item) => (
                  <option key={item.id} value={item.id}>
                    {item.name} · {item.chunk_count} {t('rag.chunks')}
                  </option>
                ))}
              </Select>
            </Field>
            {canDeleteCorpus && activeCorpus && (
              <Button variant="ghost" onClick={() => setDeleteOpen(true)}>
                <Trash2 className="h-3.5 w-3.5" aria-hidden />
                {t('rag.deleteCorpus')}
              </Button>
            )}
          </div>
        )}
        <ConfirmDeleteDialog
          open={deleteOpen}
          onClose={() => setDeleteOpen(false)}
          onConfirm={(confirmName, reason) => void deleteCorpus(confirmName, reason)}
          title={t('rag.deleteCorpusTitle', { name: activeCorpus?.name ?? '' })}
          description={t('rag.deleteCorpusBody')}
          expectedName={activeCorpus?.name ?? ''}
          loading={deleting}
        />

        <Tabs
          active={tab}
          onChange={setTab}
          tabs={[
            { key: 'corpus', label: t('rag.corpora') },
            { key: 'index', label: t('rag.indexes') },
            { key: 'queries', label: t('rag.querySets') },
            { key: 'evaluate', label: t('rag.evaluations') },
            { key: 'compare', label: t('rag.compare') },
          ]}
        />
        {projectId && !canRun && (
          <Alert tone="info">
            {t('errors.permission_denied', { permission: t('permissions.rag.run') })}
          </Alert>
        )}

        {tab === 'corpus' && (
          <div className="grid gap-4 lg:grid-cols-2">
            <Panel>
              <PanelHeader title={t('rag.createCorpus')} />
              <PanelBody className="space-y-3">
                <Field label={t('datasets.title')}>
                  <Select
                    value={datasetId}
                    onChange={(event) => setDatasetId(event.target.value)}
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
                <Field label={t('rag.corpusName')} required>
                  <Input value={corpusName} onChange={(e) => setCorpusName(e.target.value)} />
                </Field>
                <Field label={t('rag.textField')} hint={t('rag.textFieldHint')}>
                  <Input value={textField} onChange={(e) => setTextField(e.target.value)} />
                </Field>
                <div className="grid grid-cols-2 gap-3">
                  <Field label={t('rag.chunkSize')} hint={t('rag.chunkSizeHint')}>
                    <NumberField
                      value={chunkSize}
                      onValueChange={setChunkSize}
                      min={64}
                      max={4000}
                      step={64}
                      aria-label={t('rag.chunkSize')}
                    />
                  </Field>
                  <Field label={t('rag.chunkOverlap')} hint={t('rag.chunkOverlapHint')}>
                    <NumberField
                      value={chunkOverlap}
                      onValueChange={setChunkOverlap}
                      min={0}
                      max={1000}
                      step={16}
                      aria-label={t('rag.chunkOverlap')}
                    />
                  </Field>
                </div>
                {/* Parent context. Two sources: explicit fields in the row and the
                    document's first line. The second needs no special field,
                    so it works on every dataset. */}
                <Switch
                  checked={contextFromHeading}
                  onChange={(event) => setContextFromHeading(event.target.checked)}
                  label={t('rag.contextFromHeading')}
                  description={t('rag.contextFromHeadingHint')}
                />
                <Field label={t('rag.contextFields')} hint={t('rag.contextFieldsHint')}>
                  <Input
                    value={contextFieldsText}
                    onChange={(event) => setContextFieldsText(event.target.value)}
                    placeholder="title, section"
                  />
                </Field>
                <Button
                  variant="primary"
                  disabled={!canRun || !projectId || !versionId || !corpusName.trim()}
                  loading={createCorpus.isPending}
                  onClick={async () => {
                    setError(null)
                    try {
                      const created = await createCorpus.mutateAsync({
                        project_id: projectId,
                        name: corpusName.trim(),
                        dataset_version_id: versionId,
                        text_field: textField.trim(),
                        chunk_size: chunkSize,
                        chunk_overlap: chunkOverlap,
                        context_fields: contextFields,
                        context_from_heading: contextFromHeading,
                      })
                      setCorpusId(created.id)
                      setCorpusName('')
                      toast('ok', `${created.chunk_count} ${t('rag.chunks')}`)
                    } catch (exception) {
                      fail(exception)
                    }
                  }}
                >
                  <Database className="h-3.5 w-3.5" aria-hidden />
                  {t('rag.createCorpus')}
                </Button>
              </PanelBody>
            </Panel>

            {/* This panel shows the result of the SETTINGS ON THE LEFT; nothing
                is saved. It used to show the chunks of a corpus built earlier
                and the settings boxes had no effect on it. */}
            <Panel>
              <PanelHeader
                title={t('rag.previewChunks')}
                description={t('rag.previewChunksHint')}
              />
              <PanelBody className="space-y-2">
                {!versionId ? (
                  // With a corpus selected above it said "Henuz korpus yok";
                  // what this panel lacks is not a corpus but a selected data version.
                  <EmptyState
                    icon={Database}
                    title={t('insights.rag.previewEmptyTitle')}
                    description={t('insights.rag.previewEmptyBody')}
                  />
                ) : (
                  <>
                    {preview && (
                      <div
                        className={cn(
                          'grid grid-cols-2 gap-x-4 gap-y-2 rounded-panel border border-line',
                          'bg-surface-sunken px-3 py-2.5 sm:grid-cols-4',
                          previewQuery.isFetching && 'opacity-60',
                        )}
                      >
                        <div>
                          <p className="label-caps">{t('rag.chunks')}</p>
                          <p className="font-mono text-sm text-ink">
                            {preview.is_estimate && '~'}
                            {formatNumber(preview.estimated_total_chunks)}
                          </p>
                        </div>
                        <div>
                          <p className="label-caps">{t('rag.avgChars')}</p>
                          <p className="font-mono text-sm text-ink-muted">
                            {preview.chunk_chars_mean}
                          </p>
                        </div>
                        <div>
                          <p className="label-caps">{t('rag.tokensPerChunk')}</p>
                          <p className="font-mono text-sm text-ink-muted">
                            ~{preview.estimated_tokens_per_chunk}
                          </p>
                        </div>
                        {preview.context_ratio > 0 && (
                          <div>
                            <p className="label-caps">{t('rag.contextShare')}</p>
                            <p className="font-mono text-sm text-ink-muted">
                              %{(preview.context_ratio * 100).toFixed(0)}
                            </p>
                          </div>
                        )}
                        <div>
                          <p className="label-caps">{t('rag.sampledRows')}</p>
                          <p className="font-mono text-sm text-ink-muted">
                            {formatNumber(preview.sampled_rows)}/{formatNumber(preview.total_rows)}
                          </p>
                        </div>
                      </div>
                    )}

                    {preview?.warnings.map((code) => (
                      <Alert key={code} tone={PREVIEW_WARN_ONLY.has(code) ? 'warn' : 'danger'}>
                        {t(`rag.previewWarnings.${code}` as never, {
                          overlap: chunkOverlap,
                          applied: preview.effective_overlap_min ?? chunkOverlap,
                          percent: Math.round((preview.overlap_effective_ratio ?? 0) * 100),
                          // A new code without a translation does not show a raw key:
                          // it falls back to the server's description.
                          defaultValue:
                            preview.warning_details?.find((item) => item.code === code)?.message ??
                            code,
                        })}
                        {code === 'text_field_not_found' && preview.available_fields.length > 0 && (
                          <span className="mt-1 flex flex-wrap items-center gap-1">
                            {preview.available_fields.slice(0, 12).map((field) => (
                              <button
                                key={field}
                                type="button"
                                onClick={() => setTextField(field)}
                                className="rounded-panel bg-surface px-1.5 py-0.5 font-mono text-2xs text-ink-muted hover:text-ink"
                              >
                                {field}
                              </button>
                            ))}
                          </span>
                        )}
                      </Alert>
                    ))}

                    {(preview?.chunks ?? []).map((chunk) => (
                      <div
                        key={chunk.ordinal}
                        className="rounded-panel border border-line bg-surface-sunken px-2.5 py-2"
                      >
                        <p className="label-caps">
                          #{chunk.ordinal} · {chunk.text.length} {t('rag.chars')}
                        </p>
                        {chunk.context && (
                          <p className="mt-0.5 line-clamp-1 text-2xs font-medium text-signal">
                            {chunk.context}
                          </p>
                        )}
                        <p className="mt-0.5 line-clamp-3 text-2xs leading-relaxed text-ink-muted">
                          {chunk.context
                            ? chunk.text.slice(chunk.context.length).trim()
                            : chunk.text}
                        </p>
                      </div>
                    ))}
                  </>
                )}
              </PanelBody>
            </Panel>
          </div>
        )}

        {tab === 'index' && (
          <div className="space-y-4">
            <Panel>
              <PanelHeader title={t('rag.createIndex')} />
              <PanelBody className="grid gap-3 sm:grid-cols-3">
                <Field label={t('rag.indexLabel')} hint={t('rag.indexLabelHint')}>
                  <Input value={indexLabel} onChange={(e) => setIndexLabel(e.target.value)} />
                </Field>
                <Field label={t('rag.model')} className="sm:col-span-2">
                  <Select
                    value={indexSource}
                    onChange={(event) => setIndexSource(event.target.value)}
                    aria-label={t('rag.model')}
                  >
                    {catalogEmbedders.map((model) => (
                      <option key={model.id} value={`base:${model.id}`}>
                        {`${model.display_name} · ${model.hf_id ?? model.key}`}
                      </option>
                    ))}
                    {versionEmbedders.map((version) => (
                      <option key={version.id} value={`version:${version.id}`}>
                        {`${embeddingModels.get(version.fine_tuned_model_id)} v${version.version_no}`}
                      </option>
                    ))}
                    <option value="hub">{t('rag.indexModelHub')}</option>
                  </Select>
                </Field>
                {indexSource === 'hub' && (
                  <Field
                    label={t('rag.indexModelRef')}
                    hint={t('rag.indexModelRefHint')}
                    className="sm:col-span-3"
                  >
                    <Input value={modelRef} onChange={(e) => setModelRef(e.target.value)} />
                  </Field>
                )}
                <Button
                  variant="primary"
                  className="sm:col-span-3"
                  disabled={
                    !canRun ||
                    !activeCorpusId ||
                    !indexLabel.trim() ||
                    (indexSource === 'hub' && !modelRef.trim())
                  }
                  loading={createIndex.isPending}
                  onClick={async () => {
                    setError(null)
                    try {
                      await createIndex.mutateAsync({
                        label: indexLabel.trim(),
                        ...indexModelBody,
                        normalized: true,
                      })
                      setIndexLabel('')
                      toast('ok', t('rag.statuses.queued'))
                    } catch (exception) {
                      fail(exception)
                    }
                  }}
                >
                  <Layers className="h-3.5 w-3.5" aria-hidden />
                  {t('rag.createIndex')}
                </Button>
              </PanelBody>
            </Panel>
            <Panel>
              <DataTable
                columns={indexColumns}
                rows={indexes ?? []}
                rowKey={(row) => row.id}
                selectedKeys={infoIndexId ? new Set([infoIndexId]) : undefined}
                onRowClick={(row) => setInfoIndexId(row.id === infoIndexId ? '' : row.id)}
                empty={<EmptyState icon={Layers} title={t('app.empty')} />}
              />
            </Panel>
            {infoIndex ? (
              <EmbeddingInfoPanel index={infoIndex} onClose={() => setInfoIndexId('')} />
            ) : (
              (indexes?.length ?? 0) > 0 && (
                <p className="text-2xs text-ink-faint">{t('rag.embedding.pickHint')}</p>
              )
            )}
            {(indexes ?? [])
              .filter(
                (index) => index.status === 'failed' && (index.failure || index.error_message),
              )
              .map((index) => (
                // The summary is in the UI language; root cause and container output in a separate
                // block.
                <Alert key={index.id} tone="danger" title={index.label}>
                  <FailureDetails failure={index.failure} errorMessage={index.error_message} />
                </Alert>
              ))}
          </div>
        )}

        {tab === 'queries' && (
          <div className="grid gap-4 lg:grid-cols-2">
            <QuerySetFromDatasetPanel
              corpusId={activeCorpusId || undefined}
              projectId={projectId ?? undefined}
            />
            <Panel>
              <PanelHeader title={t('rag.createQuerySet')} />
              <PanelBody className="space-y-3">
                <Field label={t('rag.querySetName')} required>
                  <Input value={querySetName} onChange={(e) => setQuerySetName(e.target.value)} />
                </Field>
                <Field label={t('rag.queriesJson')} hint={t('rag.queriesJsonHint')}>
                  <Textarea
                    rows={10}
                    value={queriesText}
                    onChange={(e) => setQueriesText(e.target.value)}
                  />
                </Field>
                <Button
                  variant="primary"
                  disabled={!canRun || !activeCorpusId || !querySetName.trim()}
                  loading={createQuerySet.isPending}
                  onClick={async () => {
                    setError(null)
                    try {
                      await createQuerySet.mutateAsync({
                        name: querySetName.trim(),
                        queries: JSON.parse(queriesText),
                      })
                      setQuerySetName('')
                      toast('ok', t('rag.createQuerySet'))
                    } catch (exception) {
                      // Broken JSON is caught in the client; it used to say "beklenmeyen hata"
                      // and did not say the problem was in the typed text.
                      if (exception instanceof SyntaxError) setError(t('rag.queriesJsonInvalid'))
                      else fail(exception)
                    }
                  }}
                >
                  <ListChecks className="h-3.5 w-3.5" aria-hidden />
                  {t('rag.createQuerySet')}
                </Button>
              </PanelBody>
            </Panel>
            <Panel>
              <PanelHeader title={t('rag.querySets')} />
              <PanelBody>
                <KeyValue
                  columns={1}
                  items={(querySets ?? []).map((set) => ({
                    label: set.name,
                    value: `${set.query_count} ${t('rag.queries')}`,
                  }))}
                />
              </PanelBody>
            </Panel>
          </div>
        )}

        {tab === 'evaluate' && (
          <div className="space-y-4">
            <Panel>
              <PanelHeader title={t('rag.evaluate')} />
              <PanelBody className="grid gap-3 sm:grid-cols-4">
                <Field label={t('rag.indexLabel')}>
                  <Select
                    value={evalIndexId}
                    onChange={(e) => setEvalIndexId(e.target.value)}
                    aria-label={t('rag.indexLabel')}
                  >
                    <option value="">—</option>
                    {readyIndexes.map((index) => (
                      <option key={index.id} value={index.id}>
                        {index.label}
                      </option>
                    ))}
                  </Select>
                </Field>
                <Field label={t('rag.querySets')}>
                  <Select
                    value={evalQuerySetId}
                    onChange={(e) => setEvalQuerySetId(e.target.value)}
                    aria-label={t('rag.querySets')}
                  >
                    <option value="">—</option>
                    {(querySets ?? []).map((set) => (
                      <option key={set.id} value={set.id}>
                        {set.name}
                      </option>
                    ))}
                  </Select>
                </Field>
                <Field label={t('rag.topK')}>
                  <NumberField
                    value={topK}
                    onValueChange={setTopK}
                    min={1}
                    max={100}
                    aria-label={t('rag.topK')}
                  />
                </Field>
                <Field label={t('rag.retrievalMode')} hint={t('rag.retrievalModeHint')}>
                  <Select
                    value={retrievalMode}
                    onChange={(event) => setRetrievalMode(event.target.value)}
                    aria-label={t('rag.retrievalMode')}
                  >
                    <option value="vector">{t('rag.modes.vector')}</option>
                    <option value="keyword">{t('rag.modes.keyword')}</option>
                    <option value="hybrid">{t('rag.modes.hybrid')}</option>
                  </Select>
                </Field>
                <Field
                  label={t('rag.reranker')}
                  hint={t('rag.rerankerHint')}
                  className="sm:col-span-2"
                >
                  <Select
                    value={reranker}
                    onChange={(event) => setReranker(event.target.value)}
                    aria-label={t('rag.reranker')}
                  >
                    <option value="">{t('rag.noReranker')}</option>
                    {catalogRerankers.map((model) => (
                      <option key={model.id} value={`hub:${model.hf_id}`}>
                        {`${model.display_name} · ${model.hf_id}`}
                      </option>
                    ))}
                    {versionRerankers.map((version) => (
                      <option key={version.id} value={`version:${version.id}`}>
                        {`${rerankerModels.get(version.fine_tuned_model_id)} v${version.version_no}`}
                      </option>
                    ))}
                  </Select>
                </Field>
                {reranker && (
                  <Field label={t('rag.rerankTopN')} hint={t('rag.rerankTopNHint')}>
                    <NumberField
                      value={rerankTopN}
                      onValueChange={setRerankTopN}
                      min={topK}
                      max={200}
                      step={5}
                      aria-label={t('rag.rerankTopN')}
                    />
                  </Field>
                )}
                {readySessions.length > 0 && (
                  <Field
                    label={t('rag.answerSession')}
                    hint={t('rag.answerSessionHint')}
                    className="sm:col-span-2"
                  >
                    <Select
                      value={answerSessionId}
                      onChange={(event) => setAnswerSessionId(event.target.value)}
                      aria-label={t('rag.answerSession')}
                    >
                      <option value="">{t('rag.noAnswerSession')}</option>
                      {readySessions.map((row) => (
                        <option key={row.id} value={row.id}>
                          {`${row.name} · ${row.source_json?.label ?? row.served_model_name}`}
                        </option>
                      ))}
                    </Select>
                  </Field>
                )}
                {answerSessionId && (
                  <>
                    <Field label={t('rag.contextTopN')} hint={t('rag.contextTopNHint')}>
                      <NumberField
                        value={contextTopN}
                        onValueChange={setContextTopN}
                        min={0}
                        max={50}
                        aria-label={t('rag.contextTopN')}
                      />
                    </Field>
                    <Field label={t('rag.answerMaxTokens')}>
                      <NumberField
                        value={answerMaxTokens}
                        onValueChange={setAnswerMaxTokens}
                        min={1}
                        max={8192}
                        step={64}
                        aria-label={t('rag.answerMaxTokens')}
                      />
                    </Field>
                    <Field
                      label={t('rag.systemPrompt')}
                      hint={t('rag.systemPromptHint')}
                      className="sm:col-span-4"
                    >
                      <Textarea
                        rows={2}
                        value={systemPrompt}
                        className="font-sans"
                        onChange={(event) => setSystemPrompt(event.target.value)}
                      />
                    </Field>
                  </>
                )}
                <Button
                  variant="primary"
                  className="self-end"
                  disabled={!canRun || !evalIndexId || !evalQuerySetId}
                  loading={createEvaluation.isPending}
                  onClick={async () => {
                    setError(null)
                    try {
                      await createEvaluation.mutateAsync({
                        index_id: evalIndexId,
                        query_set_id: evalQuerySetId,
                        top_k: topK,
                        retrieval_mode: retrievalMode,
                        ...rerankerBody,
                        ...(answerSessionId
                          ? {
                              inference_session_id: answerSessionId,
                              generation: {
                                context_top_n: Math.min(contextTopN, topK),
                                max_tokens: answerMaxTokens,
                                system_prompt: systemPrompt.trim() || null,
                              },
                            }
                          : {}),
                      })
                      toast('ok', t('rag.statuses.queued'))
                    } catch (exception) {
                      fail(exception)
                    }
                  }}
                >
                  <Play className="h-3.5 w-3.5" aria-hidden />
                  {t('rag.evaluate')}
                </Button>
              </PanelBody>
            </Panel>
            <Panel>
              <DataTable
                columns={evaluationColumns}
                rows={evaluations ?? []}
                rowKey={(row) => row.id}
                selectedKeys={detailId ? new Set([detailId]) : undefined}
                onRowClick={(row) => {
                  setDetailId(row.id === detailId ? '' : row.id)
                  setQueryIndex(0)
                }}
                empty={<EmptyState icon={Search} title={t('app.empty')} />}
              />
            </Panel>

            {detail?.status === 'failed' && (detail.failure || detail.error_message) && (
              // The summary is in the UI language; container output separate, untranslated.
              <Alert tone="danger" title={t('rag.evaluationFailed')}>
                <FailureDetails failure={detail.failure} errorMessage={detail.error_message} />
              </Alert>
            )}

            {detail && answersOf(detail) && <AnswerMetricsPanel answers={answersOf(detail)!} />}

            {detail && (detail.per_query_json?.length ?? 0) > 0 && (
              <div className="grid gap-4 lg:grid-cols-[18rem_1fr]">
                <Panel>
                  <PanelHeader
                    title={t('rag.perQuery')}
                    description={`${detail.per_query_json.filter((q) => q.hit).length}/${
                      detail.per_query_json.length
                    } ${t('rag.hit')}`}
                  />
                  <PanelBody className="max-h-96 space-y-1 overflow-y-auto">
                    {detail.per_query_json.map((entry, index) => (
                      <button
                        key={`${entry.query}-${index}`}
                        type="button"
                        onClick={() => setQueryIndex(index)}
                        className={cn(
                          'flex w-full items-start gap-2 rounded-panel px-2 py-1.5 text-left',
                          'text-2xs transition-colors hover:bg-surface-sunken',
                          index === queryIndex && 'bg-signal/8 ring-1 ring-signal/25',
                        )}
                      >
                        <span
                          className={cn(
                            'mt-0.5 h-1.5 w-1.5 shrink-0 rounded-full',
                            entry.hit ? 'bg-ok' : 'bg-danger',
                          )}
                          aria-hidden
                        />
                        <span className="line-clamp-2 text-ink-muted">{entry.query}</span>
                      </button>
                    ))}
                  </PanelBody>
                </Panel>

                <Panel>
                  <PanelHeader
                    title={activeQuery?.query ?? '—'}
                    description={t('rag.perQueryHint')}
                  />
                  <PanelBody className="space-y-2">
                    {activeQuery && 'answer' in activeQuery && (
                      <div className="grid gap-2 sm:grid-cols-2" data-testid="rag-answer">
                        <div className="rounded-panel border border-line bg-surface-sunken px-2.5 py-2">
                          <p className="label-caps flex items-center gap-2">
                            {t('rag.modelAnswer')}
                            {typeof activeQuery.answer_rouge_l === 'number' && (
                              <span className="font-mono text-ink-faint">
                                {t('rag.answers.rougeL')} {activeQuery.answer_rouge_l.toFixed(3)}
                                {typeof activeQuery.answer_rouge_l_normalized === 'number' &&
                                  ` · ${t('rag.answers.normalizedShort')} ${activeQuery.answer_rouge_l_normalized.toFixed(3)}`}
                              </span>
                            )}
                          </p>
                          {typeof activeQuery.answer_support === 'number' && (
                            <p className="mt-0.5 font-mono text-2xs text-ink-faint">
                              {t('rag.answers.supportShort', {
                                value: formatPercent(activeQuery.answer_support),
                              })}
                            </p>
                          )}
                          {(activeQuery.unsupported_numbers ?? []).length > 0 && (
                            <p
                              className="mt-0.5 text-2xs text-warn"
                              data-testid="unsupported-numbers"
                            >
                              {t('rag.answers.unsupportedNumbersList', {
                                numbers: (activeQuery.unsupported_numbers ?? []).join(', '),
                              })}
                            </p>
                          )}
                          <p className="mt-0.5 whitespace-pre-wrap text-xs text-ink">
                            {activeQuery.answer ?? (
                              <span className="text-danger">
                                {t('rag.answerError')}
                                {activeQuery.error ? `: ${activeQuery.error}` : ''}
                              </span>
                            )}
                          </p>
                        </div>
                        <div className="rounded-panel border border-line px-2.5 py-2">
                          <p className="label-caps">{t('rag.referenceAnswer')}</p>
                          <p className="mt-0.5 whitespace-pre-wrap text-xs text-ink-muted">
                            {activeQuery.reference_answer || t('rag.noReference')}
                          </p>
                        </div>
                      </div>
                    )}
                    {(activeQuery?.retrieved ?? []).map((ordinal, position) => {
                      const isRelevant = activeQuery?.relevant.includes(ordinal)
                      return (
                        <div
                          key={`${ordinal}-${position}`}
                          className={cn(
                            'rounded-panel border px-2.5 py-2',
                            isRelevant ? 'border-ok/40 bg-ok/5' : 'border-line bg-surface-sunken',
                          )}
                        >
                          <p className="label-caps flex items-center gap-2">
                            <span>#{position + 1}</span>
                            <span className="font-mono">
                              {t('rag.chunk')} {ordinal}
                            </span>
                            <span className="font-mono text-ink-faint">
                              {activeQuery?.scores[position]?.toFixed(4) ?? '—'}
                            </span>
                            {isRelevant && <Badge tone="ok">{t('rag.expected')}</Badge>}
                          </p>
                          <p className="mt-0.5 line-clamp-2 text-2xs leading-relaxed text-ink-muted">
                            {chunkText(ordinal)}
                          </p>
                        </div>
                      )
                    })}

                    {/* Relevant chunks that were missed: the answer to "why did it
                        miss" is usually here. */}
                    {(activeQuery?.relevant ?? [])
                      .filter((ordinal) => !activeQuery?.retrieved.includes(ordinal))
                      .map((ordinal) => (
                        <div
                          key={`missed-${ordinal}`}
                          className="rounded-panel border border-danger/40 bg-danger/5 px-2.5 py-2"
                        >
                          <p className="label-caps flex items-center gap-2">
                            <span className="font-mono">
                              {t('rag.chunk')} {ordinal}
                            </span>
                            <Badge tone="danger">{t('rag.miss')}</Badge>
                          </p>
                          <p className="mt-0.5 line-clamp-2 text-2xs leading-relaxed text-ink-muted">
                            {chunkText(ordinal)}
                          </p>
                        </div>
                      ))}
                  </PanelBody>
                </Panel>
              </div>
            )}
          </div>
        )}

        {tab === 'compare' && (
          <div className="space-y-4">
            <Panel>
              <PanelHeader title={t('rag.compare')} description={t('rag.sameQuerySetRequired')} />
              <PanelBody className="grid gap-3 sm:grid-cols-3">
                <Field label={t('rag.baseline')}>
                  <Select
                    value={baselineId}
                    onChange={(e) => setBaselineId(e.target.value)}
                    aria-label={t('rag.baseline')}
                  >
                    <option value="">—</option>
                    {completed.map((run) => (
                      <option key={run.id} value={run.id}>
                        {labelOf(run.index_id)} · {formatDateTime(run.created_at)}
                      </option>
                    ))}
                  </Select>
                </Field>
                <Field label={t('rag.candidate')}>
                  <Select
                    value={candidateId}
                    onChange={(e) => setCandidateId(e.target.value)}
                    aria-label={t('rag.candidate')}
                  >
                    <option value="">—</option>
                    {completed.map((run) => (
                      <option key={run.id} value={run.id}>
                        {labelOf(run.index_id)} · {formatDateTime(run.created_at)}
                      </option>
                    ))}
                  </Select>
                </Field>
                <Button
                  variant="primary"
                  className="self-end"
                  disabled={!baselineId || !candidateId || baselineId === candidateId}
                  loading={compare.isPending}
                  onClick={async () => {
                    setError(null)
                    setComparison(null)
                    try {
                      setComparison(
                        await compare.mutateAsync({
                          baseline_evaluation_id: baselineId as Uuid,
                          candidate_evaluation_id: candidateId as Uuid,
                        }),
                      )
                    } catch (exception) {
                      fail(exception)
                    }
                  }}
                >
                  <ArrowRight className="h-3.5 w-3.5" aria-hidden />
                  {t('rag.runComparison')}
                </Button>
              </PanelBody>
            </Panel>

            {comparison && (
              <Panel>
                <PanelHeader
                  title={t('rag.compare')}
                  description={
                    compareRows && compareRows.k !== null && compareRows.k !== HEADLINE_K
                      ? t('rag.comparedAtK', { k: compareRows.k })
                      : undefined
                  }
                />
                <div className="overflow-x-auto">
                  <table className="w-full text-sm">
                    <thead>
                      <tr className="border-b border-line">
                        <th className="label-caps px-3 py-2 text-left">{t('rag.metric')}</th>
                        <th className="label-caps px-3 py-2 text-right">{t('rag.baseline')}</th>
                        <th className="label-caps px-3 py-2 text-right">{t('rag.candidate')}</th>
                        <th className="label-caps px-3 py-2 text-right">{t('rag.delta')}</th>
                        <th className="label-caps px-3 py-2 text-right">{t('rag.relative')}</th>
                      </tr>
                    </thead>
                    <tbody>
                      {(compareRows?.keys ?? []).map((key) => {
                        const row = comparison.comparison[key]!
                        const better = row.delta > 0
                        const same = Math.abs(row.delta) < 1e-9
                        return (
                          <tr key={key} className="border-b border-line/60 last:border-0">
                            <td className="px-3 py-2 font-mono text-xs text-ink">{key}</td>
                            <td className="px-3 py-2 text-right font-mono text-xs text-ink-muted">
                              {row.baseline.toFixed(3)}
                            </td>
                            <td className="px-3 py-2 text-right font-mono text-xs text-ink">
                              {row.candidate.toFixed(3)}
                            </td>
                            <td
                              className={`px-3 py-2 text-right font-mono text-xs ${
                                same ? 'text-ink-faint' : better ? 'text-ok' : 'text-danger'
                              }`}
                            >
                              {row.delta > 0 ? '+' : ''}
                              {row.delta.toFixed(3)}
                            </td>
                            <td
                              className={`px-3 py-2 text-right font-mono text-xs ${
                                same ? 'text-ink-faint' : better ? 'text-ok' : 'text-danger'
                              }`}
                            >
                              {row.relative > 0 ? '+' : ''}
                              {(row.relative * 100).toFixed(0)}%
                            </td>
                          </tr>
                        )
                      })}
                    </tbody>
                  </table>
                </div>
              </Panel>
            )}
          </div>
        )}
      </PageBody>
    </>
  )
}
