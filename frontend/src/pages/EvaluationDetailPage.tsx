import { ArrowLeft, Boxes, TrendingUp, XCircle } from 'lucide-react'
import { useState } from 'react'
import { useTranslation } from 'react-i18next'
import { Link, useNavigate, useParams } from 'react-router-dom'
import {
  ConfusionMatrix,
  CurveChart,
  HistogramChart,
  TrendChart,
} from '@/components/charts/SimpleCharts'
import { ConfirmActionDialog } from '@/components/domain/ConfirmDialog'
import { EvaluationStatusBadge } from '@/components/domain/EvaluationSummary'
import { EvidenceChip, EvidenceContextBar } from '@/components/domain/EvidenceChip'
import { FailureDetails } from '@/components/domain/FailureDetails'
import { NextStepsStrip } from '@/components/domain/NextStepsStrip'
import { MockBadge } from '@/components/domain/StatusBadge'
import { PageError } from '@/components/domain/PageError'
import { PageBody, PageHeader } from '@/components/layout/AppShell'
import {
  Alert,
  Badge,
  Button,
  EmptyState,
  LoadingPanel,
  Panel,
  PanelBody,
  PanelHeader,
  Select,
  Stat,
  Tabs,
  toast,
} from '@/components/ui'
import { DataTable, KeyValue } from '@/components/ui/table'
import {
  useCancelEvaluationRun,
  useEvaluationRun,
  useEvaluationRuns,
  usePredictionDiff,
  useSuiteTrend,
} from '@/hooks/queries'
import {
  intervalMethodText,
  measuredMetrics,
  precisionNote,
  quantizationLabel,
  reliabilityPoints,
  retrievalKeys,
  retrievalLabel,
} from '@/lib/evaluationMetrics'
import { ApiError, api } from '@/lib/api'
import { formatDecimal, formatNumber, formatPercent } from '@/lib/format'
import { useAuthStore } from '@/store/auth'
import {
  displayPolicyNote,
  judgeCheckText,
  judgeNoteText,
  kappaLabel,
  serverText,
} from '@/lib/serverText'
import type { EvaluationResults, JudgeSummary } from '@/lib/types'

/**
 * Ikili (olasilik tabanli) metriklerin hangi sinif icin hesaplandigi
 * (`services/evaluation.resolve_binary_task`). Sunucu secimi ve NEDENINI
 * yazar; arayuz gosterir. Eskiden pozitif sinif alfabetik son etiketti ve
 * ekranda hic yazmiyordu: FPR@TPR'nin saldiri mi normal trafik mi icin
 * oldugu anlasilmiyordu.
 */
interface BinaryTask {
  applicable: boolean
  positive_labels?: string[]
  negative_labels?: string[]
  /** `config` | `config_negative_labels` | `label_semantics` | `model_positive_class` | `minority_class` */
  source?: string
  /** `binary` | `one_vs_rest` | `grouped` */
  reduction?: string
  /** Hesaplanamadiysa nedeni (sunucu metni). */
  reason?: string
}

/** Belirsizlik blogunun bu sayfanin okudugu kismi (`uncertainty.summarize`). */
interface ConfidenceSummary {
  methods?: Record<string, string>
  /** Metrik -> [alt, ust] (guven duzeyi `level`). */
  intervals?: Record<string, [number, number]>
  /** Metrik -> tek noktaya COKMUS aralik notu. */
  degenerate_intervals?: Record<string, string>
}

/** Sunucunun yeni alanlari; genel tip `[key: string]: unknown` ile tasir. */
type Semantics = {
  binaryTask: BinaryTask | null
  positiveLabel: string | null
  confidence: ConfidenceSummary | null
  undefinedMetrics: Record<string, string>
  lossDefinition: { key: string; text?: string } | null
}

function readSemantics(results: EvaluationResults): Semantics {
  const object = (value: unknown) =>
    value !== null && typeof value === 'object' && !Array.isArray(value) ? value : null
  return {
    binaryTask: object(results.binary_task) as BinaryTask | null,
    positiveLabel: typeof results.positive_label === 'string' ? results.positive_label : null,
    confidence: object(results.confidence) as ConfidenceSummary | null,
    undefinedMetrics: (object(results.undefined_metrics) as Record<string, string> | null) ?? {},
    lossDefinition: object(results.loss_definition) as Semantics['lossDefinition'],
  }
}

/** Wilson sinir araligiyla ONARILAN aralik; digerleri yalnizca isaretlenir. */
const WILSON_BOUNDARY = 'wilson_boundary'

export default function EvaluationDetailPage() {
  const { t } = useTranslation()
  const { evalRunId } = useParams<{ evalRunId: string }>()
  const [tab, setTab] = useState('results')
  const [cell, setCell] = useState<string | null>(null)
  const [against, setAgainst] = useState<string | null>(null)
  const [cancelOpen, setCancelOpen] = useState(false)
  const cancelRun = useCancelEvaluationRun(evalRunId ?? '')

  const { data, isLoading, error, refetch } = useEvaluationRun(evalRunId, {
    refetchInterval: (query) =>
      (['queued', 'running'].includes(query.state.data?.status ?? '') ? 5000 : false) as
        number | false,
  })
  const canCancel = useAuthStore((state) => state.can('evaluation:run', data?.project_id))

  async function cancel(wasQueued: boolean) {
    try {
      await cancelRun.mutateAsync()
      toast('ok', t(wasQueued ? 'evaluations.cancelledInQueue' : 'evaluations.cancelRequested'))
      setCancelOpen(false)
    } catch (exception) {
      toast('danger', exception instanceof ApiError ? exception.message : t('errors.unknown'))
    }
  }

  if (error && !data)
    return <PageError error={error} onRetry={() => void refetch()} className="m-6" asPage />
  if (isLoading || !data) return <LoadingPanel rows={8} className="m-6" />

  const results = data.results_json
  const baseline = data.baseline_comparison_json
  const analysis = data.error_analysis_json
  const hideAccuracy = results.display_policy?.hide_accuracy
  const semantics = readSemantics(results)
  const binary = semantics.binaryTask
  const positiveLabels =
    binary?.applicable && binary.positive_labels?.length
      ? binary.positive_labels.join(' + ')
      : semantics.positiveLabel
  const positiveHint = positiveLabels
    ? t('evaluations.binaryTask.forClass', { labels: positiveLabels })
    : undefined

  // Tek noktaya cokmus guven araliklari: Wilson siniriyla onarilanlar ve
  // yalnizca isaretlenenler ayri soylenir.
  const degenerateKeys = Object.keys(semantics.confidence?.degenerate_intervals ?? {})
  const repairedKeys = degenerateKeys.filter(
    (key) => semantics.confidence?.methods?.[key] === WILSON_BOUNDARY,
  )
  const collapsedKeys = degenerateKeys.filter((key) => !repairedKeys.includes(key))
  const undefinedKeys = Object.keys(semantics.undefinedMetrics)
  const lossDefinitionKey = semantics.lossDefinition?.key
  const lossHint =
    lossDefinitionKey === 'eval_loss' || lossDefinitionKey === 'eval_loss_full_sequence'
      ? t(`evaluations.lossDefinitions.${lossDefinitionKey}`)
      : semantics.lossDefinition?.text

  // Her ogenin METRIK ANAHTARI da tasinir. Eskiden yalnizca cevrilmis
  // etiket vardi ve baseline farki `deltas[etiket]` ile araniyordu;
  // `deltas` metrik anahtariyla anahtarlanmis oldugu icin fark HICBIR
  // ZAMAN bulunmuyordu. Anahtar tasinmadan kanit satiri da bulunamaz.
  // Tanimsiz metrik (ornegin bos referansta WER) SIFIR gosterilmez: kart
  // "Tanimsiz" der ve nedenini tasir. 0 "kusursuz" okunurdu.
  const metricNumber = (key: string) =>
    typeof results[key] === 'number' ? (results[key] as number) : undefined
  const stat = (
    key: string,
    label: string,
    options: { tone?: 'signal'; hint?: string; show?: boolean } = {},
  ) => {
    if (options.show === false) return null
    const value = metricNumber(key)
    const isUndefined = key in semantics.undefinedMetrics
    if (value === undefined && !isUndefined) return null
    return { key, label, value: value ?? null, tone: options.tone, hint: options.hint }
  }
  const primaryStats = [
    stat('pr_auc', t('evaluations.prAuc'), { tone: 'signal', hint: positiveHint }),
    stat('roc_auc', t('evaluations.rocAuc'), { hint: positiveHint }),
    stat('f1_macro', 'F1 macro'),
    // Eskiden bu kart 'F1' etiketiyle accuracy gosteriyordu.
    stat('accuracy', t('evaluations.accuracy'), { show: !hideAccuracy }),
    stat('eval_loss', t('evaluations.evalLoss'), { hint: lossHint }),
    stat('perplexity', t('evaluations.perplexity')),
    // Eski kosturucu istem DAHIL kaybi raporlar; egitimdeki eval/loss ile
    // karsilastirilamaz ve ayri adla gosterilir.
    stat('eval_loss_full_sequence', t('evaluations.evalLossFull'), { hint: lossHint }),
    stat('perplexity_full_sequence', t('evaluations.perplexityFull')),
    stat('wer_raw', t('evaluations.werRaw')),
    stat('wer_normalized', t('evaluations.werNormalized'), { tone: 'signal' }),
    stat('cer_raw', t('evaluations.cerRaw')),
    stat('cer_normalized', t('evaluations.cerNormalized')),
    stat('rtf', t('evaluations.rtf')),
    // Uretim (LLM) ve getirme (gomme) metrikleri: sunucu olcuyordu ama
    // hicbir kartta ya da tabloda gosterilmiyordu; sonuc sekmesi bostu.
    // Yargic ortalamasi burada YOK: guvenilirlik hukmuyle birlikte kendi
    // sekmesinde, hukumden SONRA gosterilir.
    stat('rouge_l', t('evaluations.rouge')),
    stat('rouge_l_normalized', t('evaluations.rougeNormalized'), { tone: 'signal' }),
    stat('exact_match', t('evaluations.exactMatch')),
    stat('exact_match_normalized', t('evaluations.exactMatchNormalized')),
    stat('mrr', t('evaluations.mrr')),
    ...retrievalKeys(results).map((key) => stat(key, retrievalLabel(key))),
  ].filter((item) => item !== null)
  const allMetrics = measuredMetrics(results)
  const hasCurves = Boolean(results.roc_curve || results.pr_curve)
  const hasCalibration = Boolean(results.reliability_diagram)

  const evidence = results.evidence

  return (
    <>
      <PageHeader
        title={data.suite_name ?? t('evaluations.title')}
        description={data.model_name ?? undefined}
        badge={
          <div className="flex items-center gap-1.5">
            <EvaluationStatusBadge status={data.status} />
            {data.is_mock && <MockBadge />}
          </div>
        }
        actions={
          <div className="flex items-center gap-2">
            {canCancel && (data.status === 'queued' || data.status === 'running') && (
              <Button
                size="sm"
                variant="secondary"
                disabled={Boolean(data.cancel_requested_at)}
                onClick={() => setCancelOpen(true)}
              >
                <XCircle className="h-3.5 w-3.5" />
                {data.cancel_requested_at
                  ? t('evaluations.cancelPending')
                  : t('evaluations.cancel')}
              </Button>
            )}
            <Link to="/app/evaluations">
              <Button size="sm" variant="ghost">
                <ArrowLeft className="h-3.5 w-3.5" />
                {t('app.back')}
              </Button>
            </Link>
          </div>
        }
      />
      <ConfirmActionDialog
        open={cancelOpen}
        onClose={() => setCancelOpen(false)}
        onConfirm={() => void cancel(data.status === 'queued')}
        title={t('evaluations.cancelTitle')}
        description={t('evaluations.cancelDescription')}
        consequence={t('evaluations.cancelConsequence')}
        confirmLabel={t('evaluations.cancel')}
        loading={cancelRun.isPending}
      />
      <PageBody className="space-y-4">
        {baseline?.precision_mismatch ? (
          <Alert tone="warn">
            {t('evaluations.measuredPrecision.baselineMismatch', {
              other: quantizationLabel(baseline.precision_mismatch.other),
              candidate: quantizationLabel(baseline.precision_mismatch.candidate),
            })}
          </Alert>
        ) : (
          !data.has_baseline && <Alert tone="warn">{t('evaluations.noBaselineWarning')}</Alert>
        )}
        {results.precision && precisionNote(results.precision) && (
          <Alert tone="info" title={t('evaluations.measuredPrecision.title')}>
            {precisionNote(results.precision)}
          </Alert>
        )}
        {results.class_balance?.imbalanced && (
          <Alert tone="warn">{t('evaluations.imbalanceWarning')}</Alert>
        )}
        {results.display_policy?.note && (
          <Alert tone="info">{displayPolicyNote(results.display_policy)}</Alert>
        )}
        {/* Ozet arayuz dilinde (hata kodundan); konteyner ciktisi ayri blokta, cevrilmeden. */}
        {(data.failure || data.error_message) && (
          <Alert tone={data.status === 'cancelled' ? 'info' : 'danger'}>
            <FailureDetails failure={data.failure} errorMessage={data.error_message} />
          </Alert>
        )}
        {degenerateKeys.length > 0 && (
          <Alert tone="warn" title={t('evaluations.degenerate.title')}>
            {collapsedKeys.length > 0 && (
              <p>{t('evaluations.degenerate.collapsed', { metrics: collapsedKeys.join(', ') })}</p>
            )}
            {repairedKeys.length > 0 && (
              <p>{t('evaluations.degenerate.repaired', { metrics: repairedKeys.join(', ') })}</p>
            )}
          </Alert>
        )}
        {undefinedKeys.length > 0 && (
          <Alert tone="info" title={t('evaluations.undefinedMetrics.title')}>
            <p>{t('evaluations.undefinedMetrics.body')}</p>
            <ul className="mt-1 space-y-0.5" data-testid="undefined-metrics">
              {undefinedKeys.map((key) => (
                <li key={key}>
                  <code className="font-mono text-2xs text-ink">{key}</code>
                  {' — '}
                  {t('evaluations.undefinedMetrics.value')}
                </li>
              ))}
            </ul>
          </Alert>
        )}

        {data.model_version_id && data.status !== 'queued' && data.status !== 'running' && (
          /* Sonraki adim (R2): sonuc okunduktan sonra karar versiyon
             sayfasinda verilir; terfi kapisi dogrudan acilir. */
          <NextStepsStrip>
            <Link to={`/app/models/versions/${data.model_version_id}`}>
              <Button size="sm" variant="secondary">
                <Boxes className="h-3.5 w-3.5" />
                {t('flows.nextSteps.goToVersion')}
              </Button>
            </Link>
            {data.status === 'completed' && !data.is_mock && (
              <Link to={`/app/models/versions/${data.model_version_id}?action=promote`}>
                <Button size="sm" variant="primary">
                  <TrendingUp className="h-3.5 w-3.5" />
                  {t('flows.nextSteps.openGate')}
                </Button>
              </Link>
            )}
          </NextStepsStrip>
        )}

        {evidence && (
          <EvidenceContextBar
            context={evidence.context}
            incompleteKeys={evidence.incomplete_keys}
          />
        )}

        <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
          {primaryStats.slice(0, 8).map((stat) => {
            const line = evidence?.lines?.[stat.key]
            const delta = baseline?.deltas?.[stat.key]
            return (
              <Stat
                key={stat.key}
                label={stat.label}
                value={
                  stat.value === null ? (
                    <span className="text-ink-muted">
                      {t('evaluations.undefinedMetrics.value')}
                    </span>
                  ) : (
                    formatDecimal(stat.value, 4)
                  )
                }
                tone={stat.tone}
                hint={
                  <span className="flex flex-col gap-0.5">
                    {stat.value === null && (
                      <span>{t('evaluations.undefinedMetrics.cardHint')}</span>
                    )}
                    {stat.hint && <span>{stat.hint}</span>}
                    {delta !== undefined && (
                      <span className="tabular-nums">
                        {t('flows.evaluations.deltaVs', {
                          baseline: t(`evaluations.baselines.${baseline?.kind ?? 'none'}` as never),
                        })}{' '}
                        {delta > 0 ? '+' : ''}
                        {formatDecimal(delta, 4)}
                      </span>
                    )}
                    {line && <EvidenceChip line={line} />}
                  </span>
                }
              />
            )
          })}
        </div>

        <Tabs
          active={tab}
          onChange={setTab}
          tabs={[
            { key: 'results', label: t('evaluations.results') },
            // Egriler ve kalibrasyon yalnizca ikili skoru olan (siniflandirma)
            // sonuclarda vardir; LLM ve getirme sonucunda bos sekme acilirdi.
            ...(hasCurves ? [{ key: 'curves', label: t('evaluations.prAuc') }] : []),
            ...(hasCalibration
              ? [{ key: 'calibration', label: t('evaluations.calibration') }]
              : []),
            { key: 'errors', label: t('evaluations.errorAnalysis') },
            { key: 'trend', label: t('evaluations.trend') },
            { key: 'diff', label: t('evaluations.diff') },
            // Yargic sekmesi YALNIZCA yargic kullanildiysa cikar. Her
            // degerlendirmede bos bir sekme gostermek, B11'de duzeltilen
            // hatanin aynisi olurdu: vaat edilip verilmeyen ozellik.
            ...(results.judge ? [{ key: 'judge', label: t('evaluations.judge') }] : []),
          ]}
        />

        {tab === 'results' && (
          <div className="grid gap-4 lg:grid-cols-2">
            {binary && <BinaryTaskPanel task={binary} positiveLabel={semantics.positiveLabel} />}
            {results.confusion_matrix && results.labels && (
              <Panel>
                <PanelHeader title={t('evaluations.confusionMatrix')} />
                <PanelBody>
                  <ConfusionMatrix
                    matrix={results.confusion_matrix}
                    labels={results.labels}
                    onCellClick={(actual, predicted) => {
                      setCell(`${actual}->${predicted}`)
                      setTab('errors')
                    }}
                  />
                </PanelBody>
              </Panel>
            )}

            {results.per_class && (
              <Panel>
                <PanelHeader title={t('evaluations.perClass')} />
                <DataTable
                  dense
                  columns={[
                    {
                      key: 'label',
                      header: t('evaluations.classColumn'),
                      cell: (row) => row.label,
                    },
                    {
                      key: 'precision',
                      header: t('evaluations.precision'),
                      align: 'right',
                      cell: (row) => formatDecimal(row.precision, 4),
                    },
                    {
                      key: 'recall',
                      header: t('evaluations.recall'),
                      align: 'right',
                      cell: (row) => formatDecimal(row.recall, 4),
                    },
                    {
                      key: 'f1',
                      header: 'F1',
                      align: 'right',
                      cell: (row) => formatDecimal(row.f1, 4),
                    },
                    {
                      key: 'support',
                      header: t('evaluations.support'),
                      align: 'right',
                      cell: (row) => formatNumber(row.support),
                    },
                  ]}
                  rows={Object.entries(results.per_class).map(([label, values]) => ({
                    label,
                    ...values,
                  }))}
                  rowKey={(row) => row.label}
                />
              </Panel>
            )}

            {results.fpr_at_tpr && (
              <Panel>
                <PanelHeader
                  title={t('evaluations.fprAtTpr')}
                  description={
                    positiveHint
                      ? `${t('evaluations.alarmVolume')} · ${positiveHint}`
                      : t('evaluations.alarmVolume')
                  }
                />
                <DataTable
                  dense
                  columns={[
                    { key: 'tpr', header: 'TPR', cell: (row) => formatPercent(row.target_tpr, 0) },
                    {
                      key: 'fpr',
                      header: 'FPR',
                      align: 'right',
                      cell: (row) => formatDecimal(row.fpr, 5),
                    },
                    {
                      key: 'threshold',
                      header: t('evaluations.threshold'),
                      align: 'right',
                      cell: (row) => formatDecimal(row.threshold, 4),
                    },
                    {
                      key: 'alarm',
                      header: t('evaluations.alarmVolume'),
                      align: 'right',
                      cell: (row) => {
                        const match = results.alarm_volume_per_1000?.find(
                          (item) => item.target_tpr === row.target_tpr,
                        )
                        return match ? formatDecimal(match.positives_per_1000, 1) : '—'
                      },
                    },
                  ]}
                  rows={results.fpr_at_tpr}
                  rowKey={(row) => String(row.target_tpr)}
                />
              </Panel>
            )}

            {baseline?.available && baseline.metrics && (
              <Panel>
                <PanelHeader title={t('evaluations.baseline')} description={baseline.kind} />
                <PanelBody>
                  <KeyValue
                    items={Object.entries(baseline.metrics).map(([key, value]) => ({
                      label: key,
                      value: (
                        <span className="font-mono">
                          {formatDecimal(value, 4)}
                          {baseline.deltas?.[key] !== undefined && (
                            <span
                              className={
                                (baseline.deltas[key] ?? 0) >= 0
                                  ? 'ml-2 text-ok'
                                  : 'ml-2 text-danger'
                              }
                            >
                              Δ {formatDecimal(baseline.deltas[key], 4)}
                            </span>
                          )}
                        </span>
                      ),
                    }))}
                  />
                </PanelBody>
              </Panel>
            )}

            {allMetrics.length > 0 && (
              <Panel className="lg:col-span-2">
                <PanelHeader
                  title={t('evaluations.allMetrics')}
                  description={
                    results.judge
                      ? `${t('evaluations.allMetricsHint')} ${t('evaluations.allMetricsJudgeHint')}`
                      : t('evaluations.allMetricsHint')
                  }
                />
                <DataTable
                  dense
                  columns={[
                    {
                      key: 'metric',
                      header: t('evaluations.metricColumn'),
                      cell: (row) => <span className="font-mono text-2xs">{row.key}</span>,
                    },
                    {
                      key: 'value',
                      header: t('evaluations.valueColumn'),
                      align: 'right',
                      cell: (row) => (
                        <span className="font-mono">{formatDecimal(row.value, 4)}</span>
                      ),
                    },
                    {
                      key: 'interval',
                      header: t('evaluations.judgeInterval'),
                      align: 'right',
                      cell: (row) =>
                        row.interval ? (
                          <span className="font-mono text-2xs">
                            {formatDecimal(row.interval[0], 4)} –{' '}
                            {formatDecimal(row.interval[1], 4)}
                          </span>
                        ) : (
                          '—'
                        ),
                    },
                    {
                      key: 'method',
                      header: t('evaluations.methodColumn'),
                      cell: (row) => (
                        <span className="text-2xs text-ink-muted">{row.method ?? '—'}</span>
                      ),
                    },
                  ]}
                  rows={allMetrics.map((key) => ({
                    key,
                    value: results[key] as number,
                    interval: semantics.confidence?.intervals?.[key] ?? null,
                    method: intervalMethodText(semantics.confidence?.methods?.[key]),
                  }))}
                  rowKey={(row) => row.key}
                />
              </Panel>
            )}

            {results.subgroups && (
              <Panel className="lg:col-span-2">
                <PanelHeader title={t('evaluations.subgroups')} />
                <DataTable
                  dense
                  columns={[
                    { key: 'group', header: t('evaluations.subgroups'), cell: (row) => row.group },
                    {
                      key: 'f1',
                      header: 'F1 macro',
                      align: 'right',
                      cell: (row) => formatDecimal(row.f1_macro, 4),
                    },
                    {
                      key: 'support',
                      header: t('evaluations.support'),
                      align: 'right',
                      cell: (row) => formatNumber(row.support),
                    },
                  ]}
                  rows={Object.entries(results.subgroups).map(([group, values]) => ({
                    group,
                    f1_macro: Number(values.f1_macro ?? 0),
                    support: Number(values.support ?? 0),
                  }))}
                  rowKey={(row) => row.group}
                />
              </Panel>
            )}
          </div>
        )}

        {tab === 'curves' && (
          <div className="grid gap-4 lg:grid-cols-2">
            {results.roc_curve && (
              <Panel>
                <PanelHeader title={t('evaluations.rocAuc')} description={positiveHint} />
                <PanelBody>
                  <CurveChart
                    points={results.roc_curve.fpr.map((fpr, index) => ({
                      fpr,
                      tpr: results.roc_curve!.tpr[index] ?? 0,
                    }))}
                    xKey="fpr"
                    yKey="tpr"
                    xLabel="FPR"
                    yLabel="TPR"
                    diagonal
                    curve="linear"
                  />
                </PanelBody>
              </Panel>
            )}
            {results.pr_curve && (
              <Panel>
                <PanelHeader title={t('evaluations.prAuc')} description={positiveHint} />
                <PanelBody>
                  <CurveChart
                    points={results.pr_curve.recall.map((recall, index) => ({
                      recall,
                      precision: results.pr_curve!.precision[index] ?? 0,
                    }))}
                    xKey="recall"
                    yKey="precision"
                    xLabel={t('evaluations.recall')}
                    yLabel={t('evaluations.precision')}
                    // Ortalama kesinlik (PR-AUC) adim fonksiyonunun alanidir:
                    // her recall araliginda kesinlik sagdaki noktanin degeri.
                    curve="stepBefore"
                  />
                </PanelBody>
              </Panel>
            )}
            {!results.roc_curve && !results.pr_curve && (
              <Panel className="lg:col-span-2">
                <EmptyState title={t('app.empty')} />
              </Panel>
            )}
          </div>
        )}

        {tab === 'calibration' && (
          <div className="grid gap-4 lg:grid-cols-2">
            {results.reliability_diagram ? (
              <>
                <Panel>
                  <PanelHeader
                    title={t('evaluations.reliabilityDiagram')}
                    description={`${t('evaluations.brier')}: ${formatDecimal(results.brier_score, 5)} · ${t('evaluations.ece')}: ${formatDecimal(results.expected_calibration_error, 5)}`}
                  />
                  <PanelBody>
                    <CurveChart
                      points={reliabilityPoints(results.reliability_diagram)}
                      xKey="predicted"
                      yKey="observed"
                      xLabel={t('evaluations.predicted')}
                      yLabel={t('evaluations.observed')}
                      diagonal
                      curve="linear"
                      dots
                    />
                  </PanelBody>
                </Panel>
                <Panel>
                  <PanelHeader
                    title={t('evaluations.thresholdTool')}
                    description={t('evaluations.scoreHistogram')}
                  />
                  <PanelBody>
                    <HistogramChart
                      data={results.reliability_diagram.map((bin) => ({
                        bucket: `${bin.bin_low.toFixed(1)}`,
                        count: bin.count,
                      }))}
                    />
                    {results.recall_oriented_thresholds && (
                      <DataTable
                        dense
                        className="mt-3"
                        columns={[
                          {
                            key: 'target',
                            header: t('evaluations.recall'),
                            cell: (row) => formatPercent(row.target_tpr ?? 0, 0),
                          },
                          {
                            key: 'threshold',
                            header: t('evaluations.threshold'),
                            align: 'right',
                            cell: (row) => formatDecimal(row.threshold, 4),
                          },
                          {
                            key: 'fpr',
                            header: 'FPR',
                            align: 'right',
                            cell: (row) => formatDecimal(row.fpr, 5),
                          },
                        ]}
                        rows={results.recall_oriented_thresholds}
                        rowKey={(row) => String(row.target_tpr)}
                      />
                    )}
                  </PanelBody>
                </Panel>
              </>
            ) : (
              <Panel className="lg:col-span-2">
                <EmptyState title={t('app.empty')} description={t('evaluations.calibration')} />
              </Panel>
            )}
          </div>
        )}

        {tab === 'errors' && (
          <Panel>
            <PanelHeader
              title={t('evaluations.topErrors')}
              description={
                cell
                  ? `${t('evaluations.cellDrilldown')}: ${cell}`
                  : `${analysis.error_count ?? 0} ${t('evaluations.errorAnalysis').toLowerCase()}`
              }
              actions={
                cell && (
                  <Button size="sm" variant="ghost" onClick={() => setCell(null)}>
                    {t('app.clear')}
                  </Button>
                )
              }
            />
            <DataTable
              columns={[
                {
                  key: 'text',
                  header: t('datasets.preview'),
                  cell: (row) => (
                    <span className="line-clamp-2 max-w-xl font-mono text-2xs">
                      {String(row.text ?? row.input ?? '')}
                    </span>
                  ),
                },
                {
                  key: 'true',
                  header: t('evaluations.trueLabel'),
                  cell: (row) => <Badge tone="ok">{String(row.y_true ?? '').slice(0, 60)}</Badge>,
                },
                {
                  key: 'pred',
                  header: t('evaluations.predictedLabel'),
                  cell: (row) => (
                    <Badge tone="danger">{String(row.y_pred ?? '').slice(0, 60)}</Badge>
                  ),
                },
                {
                  key: 'score',
                  header: t('evaluations.score'),
                  align: 'right',
                  cell: (row) =>
                    row.y_score !== undefined
                      ? formatDecimal(Number(row.y_score), 4)
                      : row.loss !== undefined
                        ? formatDecimal(Number(row.loss), 4)
                        : '—',
                },
              ]}
              rows={cell ? (analysis.by_cell?.[cell] ?? []) : (analysis.top_errors ?? [])}
              rowKey={(row) => String(row.id)}
              empty={<EmptyState title={t('app.empty')} />}
            />
          </Panel>
        )}

        {tab === 'trend' && <TrendTab suiteId={data.suite_id} />}

        {tab === 'judge' && results.judge && (
          <JudgeTab
            judge={results.judge}
            evalRunId={data.id}
            projectId={data.project_id}
            completed={data.status === 'completed'}
          />
        )}

        {tab === 'diff' && (
          <DiffTab
            evalRunId={data.id}
            suiteId={data.suite_id}
            against={against}
            onAgainstChange={setAgainst}
          />
        )}
      </PageBody>
    </>
  )
}

const BINARY_SOURCES = [
  'config',
  'config_negative_labels',
  'label_semantics',
  'model_positive_class',
  'minority_class',
] as const
const BINARY_REDUCTIONS = ['binary', 'one_vs_rest', 'grouped'] as const

/**
 * Pozitif sinif: ROC-AUC, PR-AUC, sabit TPR'de FPR ve alarm hacmi HANGI
 * sinif icin hesaplandi, bu secim nereden geldi. Hesaplanamadiysa neden
 * (sunucunun gerekcesiyle) soylenir; bos bir egri sekmesi aciklamasiz kalmaz.
 */
function BinaryTaskPanel({
  task,
  positiveLabel,
}: {
  task: BinaryTask
  positiveLabel: string | null
}) {
  const { t } = useTranslation()
  const positives = task.positive_labels?.length
    ? task.positive_labels
    : positiveLabel
      ? [positiveLabel]
      : []
  const source = BINARY_SOURCES.find((item) => item === task.source)
  const reduction = BINARY_REDUCTIONS.find((item) => item === task.reduction)

  return (
    <Panel className="lg:col-span-2" data-testid="binary-task">
      <PanelHeader
        title={t('evaluations.binaryTask.title')}
        description={t('evaluations.binaryTask.description')}
      />
      <PanelBody className="space-y-2 text-xs">
        {task.applicable ? (
          <>
            <div className="flex flex-wrap items-center gap-1.5">
              <span className="label-caps">{t('evaluations.binaryTask.positive')}</span>
              {positives.map((label) => (
                <Badge key={label} tone="signal">
                  {label}
                </Badge>
              ))}
              {(task.negative_labels?.length ?? 0) > 0 && (
                <>
                  <span className="label-caps ml-2">{t('evaluations.binaryTask.negative')}</span>
                  {task.negative_labels!.map((label) => (
                    <Badge key={label} tone="neutral">
                      {label}
                    </Badge>
                  ))}
                </>
              )}
            </div>
            {reduction && (
              <p className="text-ink-muted">
                {t(`evaluations.binaryTask.reductions.${reduction}`)}
              </p>
            )}
            {source && (
              <p className="text-ink-muted">{t(`evaluations.binaryTask.sources.${source}`)}</p>
            )}
          </>
        ) : (
          <>
            <p className="text-ink">{t('evaluations.binaryTask.notApplicable')}</p>
            {task.reason && <p className="text-ink-muted">{task.reason}</p>}
          </>
        )}
      </PanelBody>
    </Panel>
  )
}

/**
 * E — Değerlendirme trendi.
 *
 * Tek bir sonuç bir eğri değildir. Grafikteki gölge güven aralığıdır ve
 * süs değil: iki nokta arasındaki hareket aralıklardan küçükse, inip çıkan
 * çizgi gerçek bir değişimi göstermez.
 */
/**
 * LLM-as-judge sekmesi.
 *
 * Tasarim karari: ortalama ile yargicin GECERLILIGI ayni ekranda ve
 * ayni agirlikta durur. Yalnizca ortalamayi gostermek, olculmemis bir
 * seyi olculmus gibi sunmak olurdu - ozelligin varlik sebebi tam olarak
 * bunu onlemekti.
 */
function JudgeTab({
  judge,
  evalRunId,
  projectId,
  completed,
}: {
  judge: JudgeSummary
  evalRunId: string
  projectId: string
  completed: boolean
}) {
  const { t } = useTranslation()
  const navigate = useNavigate()
  // Insan referans seti etiketleme projesi kurar: `labeling:manage`.
  const canManageLabels = useAuthStore((state) => state.can('labeling:manage', projectId))
  const [referenceBusy, setReferenceBusy] = useState(false)
  const [referenceError, setReferenceError] = useState<string | null>(null)

  /** Yargicin puanini GORMEDEN insanlarin puanlayacagi referans kumesi (etiketleme projesi). */
  async function createReference() {
    setReferenceBusy(true)
    setReferenceError(null)
    try {
      const project = await api.post<{ id: string }>('/v1/labeling/judge-reference', {
        eval_run_id: evalRunId,
        sample_size: 50,
      })
      toast('ok', t('evaluations.judgeReferenceCreated'))
      navigate(`/app/labeling/${project.id}`)
    } catch (exception) {
      setReferenceError(exception instanceof ApiError ? exception.message : t('errors.unknown'))
    } finally {
      setReferenceBusy(false)
    }
  }
  const interval = judge.confidence?.intervals?.judge_score
  const parseRate = judge.parse_failure_rate
  const degenerate = new Set(judge.degenerate_criteria ?? [])
  const criteria = Object.entries(judge.per_criterion ?? {})

  const validity = judge.validity
  // Uc degerli hukum. Bir boolean yetmiyordu: "olculmedi" ile "gecti"
  // ayni sey degil ve tek bayrak ikisini ayiramaz.
  const verdict = validity?.verdict ?? (judge.trustworthy ? 'trusted' : 'untrusted')
  const verdictTone = verdict === 'trusted' ? 'ok' : verdict === 'unverified' ? 'info' : 'warn'

  return (
    <div className="space-y-4">
      {/* Guvenilirlik hukmu EN USTTE. Kullanici once sayiyi gorup sonra
          uyariyi okursa, karar coktan verilmis olur. */}
      <Alert tone={verdictTone} title={t(`evaluations.judgeVerdict.${verdict}`, verdict)}>
        {/* Hukum blogu tasimayan ESKI kosularda gerekceler yalnizca
            `warnings` icinde durur; kontrol listesi olmadigi icin
            burada yazilmalari gerekir, yoksa kaybolurlar. */}
        {!validity && judge.warnings?.length ? (
          <ul className="list-disc space-y-1 pl-4">
            {judge.warnings.map((warning) => (
              <li key={warning}>{warning}</li>
            ))}
          </ul>
        ) : (
          t(`evaluations.judgeVerdictHint.${verdict}`, '')
        )}
      </Alert>

      {/* Kontrol listesi: hangisi gecti, hangisi dustu, hangisi HIC
          OLCULMEDI. Ucuncusu en kolay goz ardi edilenidir. */}
      {validity && (
        <Panel>
          <PanelHeader title={t('evaluations.judgeChecks')} />
          <PanelBody>
            <ul className="space-y-2">
              {validity.checks.map((check) => (
                <li key={check.name} className="flex items-start gap-2 text-xs">
                  <Badge
                    tone={
                      check.status === 'passed'
                        ? 'ok'
                        : check.status === 'failed'
                          ? 'danger'
                          : 'neutral'
                    }
                    className="mt-0.5 shrink-0"
                  >
                    {t(`evaluations.judgeCheckStatus.${check.status}`, check.status)}
                  </Badge>
                  <span>
                    <span className="font-medium text-ink">
                      {t(`evaluations.judgeCheckName.${check.name}`, check.name)}
                    </span>
                    <span className="text-ink-faint"> — {judgeCheckText(check)}</span>
                  </span>
                </li>
              ))}
            </ul>
          </PanelBody>
        </Panel>
      )}

      <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
        <Stat
          label={t('evaluations.judgeMean')}
          value={formatDecimal(judge.mean, 4)}
          tone={verdict === 'trusted' ? 'signal' : 'warn'}
          hint={
            interval
              ? `${t('evaluations.judgeInterval')}: ${formatDecimal(interval[0], 3)} – ${formatDecimal(interval[1], 3)}`
              : undefined
          }
        />
        <Stat
          label={t('evaluations.judgeScored')}
          value={formatNumber(judge.scored_count)}
          hint={`${t('evaluations.judgeUnscored')}: ${formatNumber(judge.unscored_count)}`}
        />
        <Stat
          label={t('evaluations.judgeParseFailure')}
          value={parseRate === null ? '—' : formatPercent(parseRate)}
          tone={parseRate !== null && parseRate >= 0.2 ? 'danger' : 'default'}
          hint={t('evaluations.judgeParseFailureHint')}
        />
        <Stat
          label={t('evaluations.judgeDistinct')}
          value={formatNumber(judge.distinct_scores)}
          tone={judge.degenerate ? 'danger' : 'default'}
          hint={`${t('evaluations.judgeStdDev')}: ${formatDecimal(judge.std_dev, 4)}`}
        />
      </div>

      <div className="grid gap-4 lg:grid-cols-2">
        <Panel>
          <PanelHeader
            title={t('evaluations.judgePerCriterion')}
            description={t('evaluations.judgeHint')}
          />
          <PanelBody>
            {criteria.length === 0 ? (
              <EmptyState title={t('app.empty')} />
            ) : (
              <div className="space-y-2">
                {criteria.map(([key, value]) => (
                  <div key={key} className="flex items-center justify-between gap-3 text-xs">
                    <span className="flex min-w-0 items-center gap-2">
                      <span className="truncate text-ink">{key}</span>
                      {/* Ayirt etmeyen olcut, genel ortalama saglikli
                          gorunurken de is gormez; tek tek isaretlenir. */}
                      {degenerate.has(key) && (
                        <Badge tone="danger" title={t('evaluations.judgeDegenerateCriterionHint')}>
                          {t('evaluations.judgeDegenerateCriterion')}
                        </Badge>
                      )}
                    </span>
                    <span className="font-mono text-ink">{formatDecimal(value, 4)}</span>
                  </div>
                ))}
              </div>
            )}
          </PanelBody>
        </Panel>

        <Panel>
          <PanelHeader
            title={t('evaluations.judgeIdentity')}
            description={t('evaluations.judgeIdentityHint')}
          />
          <PanelBody className="space-y-3">
            {judge.fingerprint ? (
              <KeyValue
                columns={1}
                items={[
                  { label: t('evaluations.judgeModel'), value: judge.model_ref ?? '—' },
                  {
                    label: t('evaluations.judgeRuntime'),
                    value: judge.runtime?.session_id
                      ? t('evaluations.judgeRuntimeSession', {
                          model: judge.runtime.served_model_name ?? '—',
                          engine: judge.runtime.engine ?? '—',
                        })
                      : t('evaluations.judgeRuntimeLocal'),
                  },
                  {
                    label: t('evaluations.judgeFingerprint'),
                    value: <span className="font-mono text-2xs">{judge.fingerprint}</span>,
                  },
                  {
                    label: t('evaluations.judgeScale'),
                    value: judge.scale ? `${judge.scale[0]} – ${judge.scale[1]}` : '—',
                  },
                  {
                    label: t('evaluations.judgeCriteria'),
                    value: judge.criteria?.join(', ') ?? criteria.map(([key]) => key).join(', '),
                  },
                ]}
              />
            ) : (
              // Kimliksiz bir puan karsilastirilamaz; bunu sessizce
              // gecmek yerine soyluyoruz.
              <Alert tone="warn">{t('evaluations.judgeIdentityMissing')}</Alert>
            )}
            <Alert tone="info" title={t('evaluations.judgeDeterministic')}>
              {t('evaluations.judgeDeterministicHint')}
            </Alert>
            {judge.reference_mean !== null && judge.reference_mean !== undefined && (
              <Stat
                label={t('evaluations.judgeReference')}
                value={formatDecimal(judge.reference_mean, 4)}
                hint={`${t('evaluations.judgeReferenceHint')} (n=${formatNumber(judge.reference_probe_count ?? 0)})`}
              />
            )}
          </PanelBody>
        </Panel>

        {/* Pozisyon takasi: determinizmin GOREMEDIGI yanlilik. */}
        <Panel>
          <PanelHeader title={t('evaluations.judgePosition')} />
          <PanelBody className="space-y-3">
            {!judge.position?.measured ? (
              <Alert tone="info">
                {judge.position?.reason
                  ? serverText(['judgeCheck'], {
                      code: judge.position.reason_code,
                      message: judge.position.reason,
                    })
                  : t('evaluations.judgePositionNotRun')}
              </Alert>
            ) : (
              <>
                <div className="grid gap-3 sm:grid-cols-2">
                  <Stat
                    label={t('evaluations.judgeFirstPositionRate')}
                    value={formatDecimal(judge.position.first_position_rate, 3)}
                    tone={judge.position.position_biased ? 'warn' : 'ok'}
                    hint={t('evaluations.judgeFirstPositionHint')}
                  />
                  <Stat
                    label={t('evaluations.judgeConflictRate')}
                    value={formatDecimal(judge.position.conflict_rate, 3)}
                    tone={judge.position.inconsistent ? 'warn' : 'ok'}
                    hint={`${t('evaluations.judgePairs')}: ${formatNumber(judge.position.pair_count ?? 0)}`}
                  />
                </div>
                {judge.position.reference_win_rate !== null &&
                  judge.position.reference_win_rate !== undefined && (
                    <Stat
                      label={t('evaluations.judgeReferenceWinRate')}
                      value={formatPercent(judge.position.reference_win_rate)}
                      hint={t('evaluations.judgeReferenceWinHint')}
                    />
                  )}
                {/* `warning_items` `warnings` ile ayni sirada uretilir; kodu
                    olmayan (eski) uyari sunucunun metniyle gosterilir. */}
                {judge.position.warnings?.map((warning, index) => (
                  <Alert key={warning} tone="warn">
                    {judgeNoteText(judge.position?.warning_items?.[index]) ?? warning}
                  </Alert>
                ))}
              </>
            )}
          </PanelBody>
        </Panel>

        {/* Insan referansi: yargicin DISARIDAN olculmesi. */}
        <Panel className="lg:col-span-2">
          <PanelHeader title={t('evaluations.judgeHumanAgreement')} />
          <PanelBody className="space-y-3">
            {!judge.human_agreement || judge.human_agreement.kappa === null ? (
              <>
                <Alert tone="info">{t('evaluations.judgeHumanNotMeasured')}</Alert>
                {referenceError && <Alert tone="danger">{referenceError}</Alert>}
                {canManageLabels && completed && (
                  <Button
                    size="sm"
                    variant="secondary"
                    loading={referenceBusy}
                    onClick={() => void createReference()}
                  >
                    {t('evaluations.judgeReferenceCreate')}
                  </Button>
                )}
              </>
            ) : (
              <>
                <div className="grid gap-3 sm:grid-cols-3">
                  <Stat
                    label={t('evaluations.judgeKappa')}
                    value={formatDecimal(judge.human_agreement.kappa, 3)}
                    tone={judge.human_agreement.meets_floor ? 'ok' : 'warn'}
                    hint={`${kappaLabel(judge.human_agreement.interpretation)} · ${t('evaluations.judgeFloor')}: ${formatNumber(judge.human_agreement.floor)}`}
                  />
                  <Stat
                    label={t('evaluations.judgeRawAgreement')}
                    value={formatPercent(judge.human_agreement.raw_agreement)}
                    hint={t('evaluations.judgeRawAgreementHint')}
                  />
                  <Stat
                    label={t('evaluations.judgeInflation')}
                    value={formatPercent(judge.human_agreement.inflation)}
                    tone="warn"
                    hint={t('evaluations.judgeInflationHint')}
                  />
                </div>
                {judge.human_agreement.underpowered && (
                  <Alert tone="warn">
                    {t('evaluations.judgeKappaUnderpowered', {
                      count: judge.human_agreement.item_count,
                      minimum: judge.human_agreement.minimum_items,
                    })}
                  </Alert>
                )}
              </>
            )}
          </PanelBody>
        </Panel>
      </div>
    </div>
  )
}

function TrendTab({ suiteId }: { suiteId: string }) {
  const { t } = useTranslation()
  const { data, isLoading } = useSuiteTrend(suiteId)

  if (isLoading) return <LoadingPanel rows={5} />
  if (!data || data.points.length < 2) {
    return <EmptyState title={t('evaluations.trendEmpty')} />
  }

  // Aynı versiyon birden fazla kez değerlendirilmiş olabilir (yeniden koşu).
  // Etiketler ayrışmazsa grafikte iki ayrı nokta aynı isimle görünür ve
  // hangisinin hangisi olduğu anlaşılmaz.
  const seen = new Map<string, number>()
  const chartData = data.points.map((point) => {
    const base = point.version_no
      ? `v${point.version_no}`
      : (point.finished_at?.slice(0, 10) ?? '—')
    const count = (seen.get(base) ?? 0) + 1
    seen.set(base, count)
    return {
      label: count === 1 ? base : `${base} (${count})`,
      value: point.value,
      band: point.interval,
      noise: point.noise,
    }
  })
  const noisy = data.points.filter((point) => point.noise === true).length

  return (
    <Panel>
      <PanelHeader
        title={`${t('evaluations.trendTitle')} — ${data.metric}`}
        description={t('evaluations.trendHint')}
        actions={
          <div className="flex gap-2">
            <Badge tone="ok">
              {t('evaluations.trendBest')}: {formatDecimal(data.best ?? 0, 4)}
            </Badge>
            <Badge>
              {t('evaluations.trendLatest')}: {formatDecimal(data.latest ?? 0, 4)}
            </Badge>
          </div>
        }
      />
      <PanelBody className="space-y-3">
        <TrendChart data={chartData} lowerIsBetter={data.lower_is_better} />
        {noisy > 0 && <Alert tone="warn">{t('evaluations.trendNoise')}</Alert>}
        {data.excluded_mock > 0 && (
          <Alert tone="info">
            {t('evaluations.trendExcludedMock', { count: data.excluded_mock })}
          </Alert>
        )}
        <DataTable
          columns={[
            {
              key: 'version',
              header: t('evaluations.trendVersion'),
              cell: (row) => (
                <Link className="font-mono text-2xs" to={`/app/evaluations/${row.eval_run_id}`}>
                  {row.version_no ? `v${row.version_no}` : row.eval_run_id.slice(0, 8)}
                </Link>
              ),
            },
            {
              key: 'model',
              header: t('evaluations.trendModel'),
              cell: (row) => row.model_name ?? '—',
            },
            {
              key: 'value',
              header: data.metric,
              align: 'right',
              cell: (row) => formatDecimal(row.value, 4),
            },
            {
              key: 'interval',
              header: t('evaluations.ci95'),
              align: 'right',
              cell: (row) =>
                row.interval
                  ? `${formatDecimal(row.interval[0], 3)} – ${formatDecimal(row.interval[1], 3)}`
                  : '—',
            },
            {
              key: 'n',
              header: 'n',
              align: 'right',
              cell: (row) => (row.sample_count == null ? '—' : formatNumber(row.sample_count)),
            },
            {
              key: 'delta',
              header: 'Δ',
              align: 'right',
              cell: (row) =>
                row.delta == null ? (
                  '—'
                ) : (
                  <Badge tone={row.noise ? 'warn' : row.improved ? 'ok' : 'danger'}>
                    {row.delta > 0 ? '+' : ''}
                    {formatDecimal(row.delta, 4)}
                  </Badge>
                ),
            },
          ]}
          rows={data.points}
          rowKey={(row) => row.eval_run_id}
        />
      </PanelBody>
    </Panel>
  )
}

/**
 * F — Örnek bazında fark.
 *
 * Toplam puanın düşmesi neyin bozulduğunu söylemez. Ortalama aynı kalırken
 * yarısının düzelip yarısının bozulması da mümkündür; `churn` bunu görünür
 * kılar.
 */
function DiffTab({
  evalRunId,
  suiteId,
  against,
  onAgainstChange,
}: {
  evalRunId: string
  suiteId: string
  against: string | null
  onAgainstChange: (value: string | null) => void
}) {
  const { t } = useTranslation()
  const { data: runs } = useEvaluationRuns({ suite_id: suiteId, limit: 50 })
  const candidates = (runs?.items ?? []).filter(
    (run) => run.id !== evalRunId && run.status === 'completed',
  )
  const { data, isLoading, error } = usePredictionDiff(evalRunId, against)

  return (
    <Panel>
      <PanelHeader title={t('evaluations.diffTitle')} description={t('evaluations.diffHint')} />
      <PanelBody className="space-y-3">
        {candidates.length === 0 ? (
          <EmptyState title={t('evaluations.diffNone')} />
        ) : (
          <div className="max-w-md">
            <Select
              value={against ?? ''}
              onChange={(event) => onAgainstChange(event.target.value || null)}
              placeholder={t('evaluations.diffPick')}
              aria-label={t('evaluations.diffAgainst')}
              items={candidates.map((run) => {
                const label = run.finished_at?.slice(0, 16) ?? run.id.slice(0, 8)
                return { value: run.id, label, text: label }
              })}
            />
          </div>
        )}

        {error && <Alert tone="danger">{(error as Error).message}</Alert>}
        {isLoading && against && <LoadingPanel rows={4} />}

        {data && (
          <>
            {data.matched_by === 'index' && (
              <Alert tone="warn">{t('evaluations.diffMatchedByIndex')}</Alert>
            )}
            <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
              <Stat
                label={t('evaluations.diffChurn')}
                value={formatNumber(data.churn)}
                hint={t('evaluations.diffChurnHint')}
                tone="signal"
              />
              <Stat
                label={t('evaluations.diffRegressed')}
                value={formatNumber(data.counts.regressed)}
              />
              <Stat
                label={t('evaluations.diffImproved')}
                value={formatNumber(data.counts.improved)}
              />
              <Stat
                label={t('evaluations.diffCompared')}
                value={formatNumber(data.counts.compared)}
                hint={
                  data.counts.unmatched > 0
                    ? `${t('evaluations.diffUnmatched')}: ${data.counts.unmatched}`
                    : undefined
                }
              />
            </div>

            {(['regressed', 'improved'] as const).map((bucket) => (
              <div key={bucket} className="space-y-1.5">
                <h3 className="text-xs font-medium text-ink">
                  {bucket === 'regressed'
                    ? t('evaluations.diffRegressed')
                    : t('evaluations.diffImproved')}
                </h3>
                <DataTable
                  columns={[
                    {
                      key: 'text',
                      header: t('datasets.preview'),
                      cell: (row) => (
                        <span className="line-clamp-2 max-w-md font-mono text-2xs">{row.text}</span>
                      ),
                    },
                    {
                      key: 'true',
                      header: t('evaluations.trueLabel'),
                      cell: (row) => (
                        <span className="font-mono text-2xs">{row.y_true.slice(0, 60)}</span>
                      ),
                    },
                    {
                      key: 'base',
                      header: t('evaluations.diffBase'),
                      cell: (row) => (
                        <span className="font-mono text-2xs">{row.base_pred.slice(0, 60)}</span>
                      ),
                    },
                    {
                      key: 'candidate',
                      header: t('evaluations.diffCandidate'),
                      cell: (row) => (
                        <Badge tone={bucket === 'regressed' ? 'danger' : 'ok'}>
                          {row.candidate_pred.slice(0, 60)}
                        </Badge>
                      ),
                    },
                    {
                      key: 'delta',
                      header: 'Δ',
                      align: 'right',
                      cell: (row) => formatDecimal(row.delta, 4),
                    },
                  ]}
                  rows={data[bucket]}
                  rowKey={(row) => `${bucket}-${row.id}`}
                  empty={<EmptyState title={t('app.empty')} />}
                />
              </div>
            ))}
          </>
        )}
      </PanelBody>
    </Panel>
  )
}
