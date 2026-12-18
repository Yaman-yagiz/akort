import { FileCheck2, FlaskConical, Plus, Star, StarOff, Trash2 } from 'lucide-react'
import { useEffect, useState } from 'react'
import { useTranslation } from 'react-i18next'
import { useNavigate, useSearchParams } from 'react-router-dom'
import { ConfirmDeleteDialog } from '@/components/domain/ConfirmDialog'
import { EvaluationStatusBadge, HeadlineMetric } from '@/components/domain/EvaluationSummary'
import { StartEvaluationDialog } from '@/components/domain/StartEvaluationDialog'
import { SuiteSettingsFields } from '@/components/domain/SuiteSettingsFields'
import { MockBadge } from '@/components/domain/StatusBadge'
import { PageBody, PageHeader } from '@/components/layout/AppShell'
import {
  Alert,
  Badge,
  Button,
  Dialog,
  EmptyState,
  Field,
  Input,
  LoadingPanel,
  Panel,
  PanelBody,
  PanelHeader,
  Select,
  Checkbox,
  toast,
} from '@/components/ui'
import { Column, DataTable, Pagination } from '@/components/ui/table'
import {
  useDatasetVersions,
  useDatasets,
  useEvaluationRuns,
  useSuites,
  type EvaluationRunSummary,
} from '@/hooks/queries'
import { ApiError, api } from '@/lib/api'
import { formatDateTime, shortId } from '@/lib/format'
import { DEFAULT_SUITE_SETTINGS, buildSuiteConfig, judgeProblem } from '@/lib/suiteSettings'
import { useAuthStore } from '@/store/auth'
import { useUiStore } from '@/store/ui'
import type { EvaluationSuite, Page } from '@/lib/types'

const TASK_TYPES = ['text-classification', 'llm-sft', 'embedding', 'asr'] as const

export default function EvaluationsPage() {
  const { t } = useTranslation()
  const navigate = useNavigate()
  const projectId = useUiStore((state) => state.activeProjectId)
  // Creating a set, marking gold and starting an evaluation need `evaluation:run`.
  const canEvaluate = useAuthStore((state) => state.can('evaluation:run', projectId))
  // Deleting a test set needs `evaluation:delete` (maintainer, owner, admin).
  const isAdmin = useAuthStore((state) => state.can('evaluation:delete'))
  const [suiteToDelete, setSuiteToDelete] = useState<EvaluationSuite | null>(null)
  const [deletingSuite, setDeletingSuite] = useState(false)
  const [goldBusy, setGoldBusy] = useState<string | null>(null)
  const [open, setOpen] = useState(false)
  const [evaluateOpen, setEvaluateOpen] = useState(false)
  const [searchParams, setSearchParams] = useSearchParams()
  const [name, setName] = useState('')
  const [taskType, setTaskType] = useState('text-classification')
  const [datasetId, setDatasetId] = useState('')
  const [versionId, setVersionId] = useState('')
  const [isGold, setIsGold] = useState(false)
  const [settings, setSettings] = useState(DEFAULT_SUITE_SETTINGS)
  const [error, setError] = useState<string | null>(null)

  const { data: suites, refetch: refetchSuites } = useSuites(projectId ?? undefined)
  const [limit, setLimit] = useState(25)
  const [offset, setOffset] = useState(0)
  const {
    data: runs,
    isLoading,
    refetch: refetchRuns,
  } = useEvaluationRuns({
    project_id: projectId ?? undefined,
    limit,
    offset,
  })
  const { data: datasets } = useDatasets({ project_id: projectId ?? undefined, limit: 100 })
  const { data: versions } = useDatasetVersions(datasetId || undefined)
  const rows = (runs as Page<EvaluationRunSummary> | undefined)?.items ?? []

  async function toggleGold(suite: EvaluationSuite) {
    setGoldBusy(suite.id)
    try {
      // When another set is made gold, the old one stops being gold automatically.
      await api.post(`/v1/evaluation-suites/${suite.id}/gold`, undefined, {
        is_gold: !suite.is_gold,
      })
      await refetchSuites()
    } catch (exception) {
      toast('danger', exception instanceof ApiError ? exception.message : t('errors.unknown'))
    } finally {
      setGoldBusy(null)
    }
  }

  async function deleteSuite(confirmName: string, reason: string) {
    if (!suiteToDelete) return
    setDeletingSuite(true)
    try {
      const result = await api.post<{ runs_deleted: number }>(
        `/v1/evaluation-suites/${suiteToDelete.id}/delete`,
        { confirm_name: confirmName, reason: reason || undefined },
      )
      setSuiteToDelete(null)
      toast('ok', t('evaluations.suiteDeleted', { count: result.runs_deleted }))
      await Promise.all([refetchSuites(), refetchRuns()])
    } catch (exception) {
      toast('danger', exception instanceof ApiError ? exception.message : t('errors.unknown'))
    } finally {
      setDeletingSuite(false)
    }
  }

  // Reached from the evaluation dialog via the "no set" path: ?newSuite=1.
  const newSuiteRequested = searchParams.get('newSuite') === '1'
  useEffect(() => {
    if (!newSuiteRequested) return
    if (canEvaluate) setOpen(true)
    setSearchParams(
      (params) => {
        params.delete('newSuite')
        return params
      },
      { replace: true },
    )
  }, [newSuiteRequested, canEvaluate, setSearchParams])

  const columns: Column<EvaluationRunSummary>[] = [
    {
      // What is being evaluated (UX-8): the version name, otherwise the checkpoint.
      key: 'target',
      header: t('flows.evaluations.target'),
      cell: (row) =>
        row.inference_session_id || row.target_json?.kind === 'inference_session' ? (
          // Session target: from the identity at creation time ("session · model").
          <span className="inline-flex items-center gap-1.5">
            <Badge tone="info">{t('flows.evaluations.sessionTarget')}</Badge>
            <span className="font-mono text-xs text-ink">{row.model_name ?? '—'}</span>
          </span>
        ) : row.model_name || row.model_version_id ? (
          <span className="font-mono text-xs text-ink">
            {row.model_name ?? shortId(row.model_version_id)}
          </span>
        ) : row.checkpoint_id ? (
          <span className="font-mono text-2xs text-ink-muted">
            {t('flows.lineage.checkpoint')} {shortId(row.checkpoint_id)}
          </span>
        ) : (
          '—'
        ),
    },
    {
      key: 'suite',
      header: t('evaluations.suites'),
      cell: (row) => {
        const suite = suites?.find((item) => item.id === row.suite_id)
        return (
          <span className="flex items-center gap-2">
            <span className="text-ink">{suite?.name ?? '—'}</span>
            {suite?.is_gold && <Badge tone="signal">{t('evaluations.goldSet')}</Badge>}
            {row.is_mock && <MockBadge />}
          </span>
        )
      },
    },
    {
      key: 'status',
      header: t('infrastructure.status'),
      cell: (row) => <EvaluationStatusBadge status={row.status} />,
    },
    {
      key: 'headline',
      header: t('flows.evaluations.headline'),
      cell: (row) => <HeadlineMetric metric={row.headline_metric} status={row.status} />,
    },
    {
      key: 'baseline',
      header: t('evaluations.baseline'),
      cell: (row) =>
        row.baseline_kind ? (
          <span className="font-mono text-2xs">
            {t(`evaluations.baselines.${row.baseline_kind}` as never)}
          </span>
        ) : (
          <Badge tone="warn">{t('evaluations.noBaseline')}</Badge>
        ),
    },
    {
      key: 'created',
      header: t('audit.timestamp'),
      align: 'right',
      cell: (row) => <span className="text-2xs">{formatDateTime(row.created_at)}</span>,
    },
  ]

  async function handleCreateSuite() {
    if (!projectId || !versionId) return
    setError(null)
    try {
      await api.post('/v1/evaluation-suites', {
        project_id: projectId,
        name,
        task_type: taskType,
        modality: 'text',
        dataset_version_id: versionId,
        metric_config: {
          primary_metric: taskType === 'text-classification' ? 'f1_macro' : 'eval_loss',
          baseline: 'majority',
          tpr_operating_points: [0.9, 0.95, 0.99],
          error_analysis_top_n: 50,
          // Split, sample count, system prompt, subgroup and judge (these used to be
          // only in the API).
          ...buildSuiteConfig(taskType, settings),
        },
        is_gold: isGold,
      })
      toast('ok', t('evaluations.createSuite'))
      setOpen(false)
      setName('')
      setSettings(DEFAULT_SUITE_SETTINGS)
      void refetchSuites()
    } catch (exception) {
      setError(exception instanceof ApiError ? exception.message : t('errors.unknown'))
    }
  }

  return (
    <>
      <PageHeader
        title={t('evaluations.title')}
        description={t('evaluations.subtitle')}
        actions={
          canEvaluate && (
            <>
              <Button size="sm" variant="secondary" onClick={() => setOpen(true)}>
                <Plus className="h-3.5 w-3.5" />
                {t('evaluations.createSuite')}
              </Button>
              <Button
                size="sm"
                variant="primary"
                disabled={!projectId}
                onClick={() => setEvaluateOpen(true)}
              >
                <FlaskConical className="h-3.5 w-3.5" />
                {t('evaluations.run')}
              </Button>
            </>
          )
        }
      />
      <PageBody className="space-y-4">
        <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-3">
          {suites?.map((suite) => (
            <Panel key={suite.id}>
              <PanelHeader
                title={suite.name}
                description={suite.description ?? undefined}
                actions={suite.is_gold && <Badge tone="signal">{t('evaluations.goldSet')}</Badge>}
              />
              <PanelBody>
                <p className="font-mono text-2xs text-ink-faint">
                  {suite.task_type} · {t('evaluations.suiteRuns', { count: suite.run_count ?? 0 })}
                </p>
                {suite.is_gold && (
                  <p className="mt-2 text-2xs text-ink-muted">{t('evaluations.goldHint')}</p>
                )}
                {(canEvaluate || isAdmin) && (
                  <div className="mt-3 flex items-center justify-end gap-1">
                    {canEvaluate && (
                      <Button
                        size="sm"
                        variant="ghost"
                        loading={goldBusy === suite.id}
                        onClick={() => void toggleGold(suite)}
                      >
                        {suite.is_gold ? (
                          <StarOff className="h-3.5 w-3.5" aria-hidden />
                        ) : (
                          <Star className="h-3.5 w-3.5" aria-hidden />
                        )}
                        {suite.is_gold ? t('evaluations.unsetGold') : t('evaluations.setGold')}
                      </Button>
                    )}
                    {isAdmin && (
                      <Button
                        size="icon"
                        variant="ghost"
                        className="text-danger hover:bg-danger/10"
                        aria-label={t('evaluations.deleteSuite')}
                        // A gold set is not deleted: the promote gate uses it. The reason is shown.
                        title={
                          suite.is_gold
                            ? t('evaluations.deleteGoldBlocked')
                            : t('evaluations.deleteSuite')
                        }
                        disabled={suite.is_gold}
                        onClick={() => setSuiteToDelete(suite)}
                      >
                        <Trash2 className="h-4 w-4" />
                      </Button>
                    )}
                  </div>
                )}
              </PanelBody>
            </Panel>
          ))}
        </div>

        {isLoading && <LoadingPanel rows={4} />}

        <Panel>
          <PanelHeader title={t('evaluations.title')} />
          <DataTable
            columns={columns}
            rows={rows}
            rowKey={(row) => row.id}
            onRowClick={(row) => navigate(`/app/evaluations/${row.id}`)}
            empty={
              <EmptyState
                icon={FileCheck2}
                title={t('evaluations.emptyTitle')}
                description={t('evaluations.emptyBody')}
                action={
                  canEvaluate &&
                  projectId && (
                    <Button size="sm" variant="primary" onClick={() => setEvaluateOpen(true)}>
                      <FlaskConical className="h-3.5 w-3.5" />
                      {t('evaluations.run')}
                    </Button>
                  )
                }
              />
            }
          />
          <Pagination
            total={runs?.total ?? 0}
            limit={limit}
            offset={offset}
            onChange={setOffset}
            onLimitChange={setLimit}
          />
        </Panel>
      </PageBody>

      <StartEvaluationDialog
        open={evaluateOpen}
        onClose={() => setEvaluateOpen(false)}
        projectId={projectId}
      />

      <Dialog
        open={open}
        onClose={() => setOpen(false)}
        title={t('evaluations.createSuite')}
        footer={
          <>
            <Button variant="ghost" onClick={() => setOpen(false)}>
              {t('app.cancel')}
            </Button>
            <Button
              variant="primary"
              disabled={!name.trim() || !versionId || judgeProblem(settings) !== null}
              onClick={handleCreateSuite}
            >
              {t('app.create')}
            </Button>
          </>
        }
      >
        <div className="space-y-4">
          {error && <Alert tone="danger">{error}</Alert>}
          <Field label={t('evaluations.suiteName')} required>
            <Input value={name} onChange={(event) => setName(event.target.value)} />
          </Field>
          <Field label={t('datasets.taskType')} required>
            <Select value={taskType} onChange={(event) => setTaskType(event.target.value)}>
              {TASK_TYPES.map((value) => (
                <option key={value} value={value}>
                  {value}
                </option>
              ))}
            </Select>
          </Field>
          <Field label={t('datasets.title')} required>
            <Select
              value={datasetId}
              onChange={(event) => {
                setDatasetId(event.target.value)
                setVersionId('')
              }}
            >
              <option value="">—</option>
              {datasets?.items.map((dataset) => (
                <option key={dataset.id} value={dataset.id}>
                  {dataset.name}
                </option>
              ))}
            </Select>
          </Field>
          <Field label={t('datasets.version')} required>
            <Select value={versionId} onChange={(event) => setVersionId(event.target.value)}>
              <option value="">—</option>
              {versions
                ?.filter((version) => version.status === 'ready')
                .map((version) => (
                  <option key={version.id} value={version.id}>
                    v{version.version_no}
                  </option>
                ))}
            </Select>
          </Field>
          <Checkbox
            checked={isGold}
            onChange={(event) => setIsGold(event.target.checked)}
            label={t('evaluations.goldSet')}
          />
          <p className="text-2xs text-ink-faint">{t('evaluations.goldHint')}</p>
          <SuiteSettingsFields taskType={taskType} value={settings} onChange={setSettings} />
        </div>
      </Dialog>
      <ConfirmDeleteDialog
        open={suiteToDelete !== null}
        onClose={() => setSuiteToDelete(null)}
        onConfirm={(confirmName, reason) => void deleteSuite(confirmName, reason)}
        title={t('evaluations.deleteSuite')}
        description={t('evaluations.deleteSuiteDescription', {
          count: suiteToDelete?.run_count ?? 0,
        })}
        expectedName={suiteToDelete?.name ?? ''}
        loading={deletingSuite}
      />
    </>
  )
}
