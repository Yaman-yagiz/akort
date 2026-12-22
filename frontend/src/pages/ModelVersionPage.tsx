import {
  Archive,
  ArchiveRestore,
  ArrowLeft,
  CheckCircle2,
  ChevronRight,
  Download,
  FlaskConical,
  PackageOpen,
  ShieldAlert,
  Trash2,
  TrendingUp,
  UploadCloud,
} from 'lucide-react'
import { Fragment, useEffect, useRef, useState, type ReactNode } from 'react'
import { useTranslation } from 'react-i18next'
import { useQueryClient } from '@tanstack/react-query'
import { ApprovalBanner } from '@/components/domain/ApprovalBanner'
import { ConfirmDeleteDialog } from '@/components/domain/ConfirmDialog'
import { DossierTab } from '@/components/domain/DossierTab'
import { MarkdownCardPanel } from '@/components/domain/MarkdownCardPanel'
import { Link, useNavigate, useParams, useSearchParams } from 'react-router-dom'
import { MetricGroupsTable } from '@/components/domain/MetricGroupsTable'
import {
  PromoteComparisonTable,
  type GateComparison,
} from '@/components/domain/PromoteComparisonTable'
import { PublishToHubDialog } from '@/components/domain/PublishToHubDialog'
import { ReadinessChecklist } from '@/components/domain/ReadinessChecklist'
import { EvaluationStatusBadge, HeadlineMetric } from '@/components/domain/EvaluationSummary'
import {
  NO_VERSION_PERMISSIONS,
  primaryActionFor,
  readinessItems,
  type VersionAction,
  type VersionPermissions,
} from '@/components/domain/lifecycle'
import { StartEvaluationDialog } from '@/components/domain/StartEvaluationDialog'
import { MockBadge, ModelStatusBadge } from '@/components/domain/StatusBadge'
import { PageError } from '@/components/domain/PageError'
import { PageBody, PageHeader } from '@/components/layout/AppShell'
import {
  Alert,
  Badge,
  Button,
  Code,
  CollapsiblePanel,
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
import {
  useChangeModelStatus,
  useCreateExport,
  useDatasetVersion,
  useDeleteModelVersion,
  useEvaluationRuns,
  useExportTargets,
  activeExportsInterval,
  useExports,
  useJob,
  useModelCard,
  useModelFiles,
  useModelVersion,
  useProject,
  usePromoteGate,
  useRun,
  useRunCheckpoints,
  useSuites,
  queryKeys,
  type EvaluationRunSummary,
} from '@/hooks/queries'
import { useRequestApproval } from '@/hooks/enterprise'
import { ApiError, api } from '@/lib/api'
import { copyText } from '@/lib/clipboard'
import {
  formatBytes,
  formatDateTime,
  formatDecimal,
  formatNumber,
  formatRelative,
  shortId,
} from '@/lib/format'
import { metricLabel } from '@/lib/metrics'
import { useContextCommands } from '@/lib/paletteContext'
import { gateReasonText } from '@/lib/serverText'
import { useAuthStore } from '@/store/auth'
import type { FileNode, ModelVersionDetail, Page } from '@/lib/types'

export default function ModelVersionPage() {
  const { t, i18n } = useTranslation()
  const queryClient = useQueryClient()
  const { versionId } = useParams<{ versionId: string }>()
  const navigate = useNavigate()
  const [searchParams, setSearchParams] = useSearchParams()
  const [tab, setTab] = useState('overview')
  const [promoteOpen, setPromoteOpen] = useState(false)
  const [exportOpen, setExportOpen] = useState(false)
  const [publishOpen, setPublishOpen] = useState(false)
  const [evaluateOpen, setEvaluateOpen] = useState(false)
  const [archiveOpen, setArchiveOpen] = useState(false)
  const [deleteOpen, setDeleteOpen] = useState(false)
  const [overrideReason, setOverrideReason] = useState('')
  // The justification error only after a submit attempt or after the field is touched:
  // the dialog does not shout "gerekce yazmalisiniz" as soon as it opens.
  const [overrideTouched, setOverrideTouched] = useState(false)
  const overrideRef = useRef<HTMLTextAreaElement>(null)
  const [exportTarget, setExportTarget] = useState('adapter-only')
  const [quantization, setQuantization] = useState('Q4_K_M')
  const [error, setError] = useState<string | null>(null)

  const { data: version, isLoading, error: versionError, refetch } = useModelVersion(versionId)
  const { data: files } = useModelFiles(versionId)
  // Merged models can have dozens of safetensors shards.
  const { paged: pagedFiles, pagination: filePagination } = usePagedRows(files?.files ?? [], 25)
  const { data: card } = useModelCard(versionId)
  // The promote gate is read as soon as the page opens (GET, no side effects): readiness
  // used to show only after pressing "Promote et", inside a dialog.
  const { data: gate, isLoading: gateLoading } = usePromoteGate(versionId)
  const { data: exportJobs } = useExports(
    { model_version_id: versionId },
    { refetchInterval: activeExportsInterval },
  )
  const { data: evaluationPage } = useEvaluationRuns({ model_version_id: versionId, limit: 50 })
  const evaluations = ((evaluationPage as Page<EvaluationRunSummary> | undefined)?.items ??
    []) as EvaluationRunSummary[]
  const { data: suites } = useSuites(version?.project_id ?? undefined)
  const { data: targets } = useExportTargets()
  // Hub publishing has its own dialog (repo, source and visibility are asked); when chosen
  // in this list it returned `hub_repo_id_empty` with an empty configuration.
  const exportTargets = (Array.isArray(targets) ? targets : []).filter(
    (target) => target.target !== 'huggingface-hub',
  )
  const selectedTarget = exportTargets.find((target) => target.target === exportTarget)
  /** The server text is ASCII Turkish; shown in the UI language if there is a translation. */
  const translated = (key: string, fallback: string) =>
    i18n.exists(key) ? String(t(key as never)) : fallback
  const changeStatus = useChangeModelStatus()
  const deleteVersion = useDeleteModelVersion()
  const createExport = useCreateExport()
  const requestApproval = useRequestApproval()
  const { data: project, refetch: refetchProject } = useProject(version?.project_id ?? undefined)
  // Lineage chain: names and links instead of short UUIDs.
  const { data: sourceRun } = useRun(version?.source_run_id ?? undefined)
  const { data: sourceJob } = useJob(sourceRun?.job_id)
  const { data: datasetVersion } = useDatasetVersion(sourceJob?.dataset_version_id ?? undefined)
  const { data: runCheckpoints } = useRunCheckpoints(version?.source_run_id ?? undefined)
  // If the rule is on, the promote button asks for approval DIRECTLY: getting a 409 and
  // then saying "ask for approval" would show the user one more error step.
  const twoPerson = Boolean(project?.require_two_person)
  // Buttons follow the permissions in the version's project (RBAC); the server decides.
  // With the two-person rule on, promotion and Hub publishing open a request (`model:write`).
  const versionProjectId = version?.project_id
  const canEvaluateRun = useAuthStore((state) => state.can('evaluation:run', versionProjectId))
  const canModelWrite = useAuthStore((state) => state.can('model:write', versionProjectId))
  const canPromoteDirect = useAuthStore((state) => state.can('model:promote', versionProjectId))
  const canArchiveVersion = useAuthStore((state) => state.can('model:delete', versionProjectId))
  const canExportRun = useAuthStore((state) => state.can('export:run', versionProjectId))
  const canPublishDirect = useAuthStore((state) => state.can('export:publish', versionProjectId))
  const live = version !== undefined && !version.is_mock
  const can: VersionPermissions = live
    ? {
        evaluate: canEvaluateRun,
        validate: canModelWrite,
        promote: twoPerson ? canModelWrite : canPromoteDirect,
        export: canExportRun,
      }
    : NO_VERSION_PERMISSIONS
  const canPublish = live && (twoPerson ? canModelWrite : canPublishDirect)
  const canArchive = live && canArchiveVersion
  // Deleting needs the archive permission too; a mock run's version can be deleted.
  // The server keeps a version that is promoted, exported, evaluated or still used.
  const canDelete = canArchiveVersion && version?.status !== 'promoted'
  const canEditVersion = live && canModelWrite

  const completedEvaluations = evaluations.filter((item) => item.status === 'completed')
  const goldSuiteId = gate?.gold_suite_id ?? suites?.find((suite) => suite.is_gold)?.id ?? null
  // If there is a gold set, "evaluated" is its result: the promote gate checks it too.
  const evaluated = goldSuiteId
    ? completedEvaluations.some((item) => item.suite_id === goldSuiteId)
    : completedEvaluations.length > 0
  const primaryAction = version ? primaryActionFor(version, evaluated, can) : null

  // Arriving from another page with an action: ?action=export|promote|evaluate.
  const requestedAction = searchParams.get('action')
  useEffect(() => {
    if (!requestedAction || !version) return
    if (requestedAction === 'export') setExportOpen(true)
    if (requestedAction === 'promote') setPromoteOpen(true)
    if (requestedAction === 'evaluate') setEvaluateOpen(true)
    setSearchParams(
      (params) => {
        params.delete('action')
        return params
      },
      { replace: true },
    )
  }, [requestedAction, version, setSearchParams])

  // On every open the justification field starts as "untouched".
  useEffect(() => {
    if (promoteOpen) setOverrideTouched(false)
  }, [promoteOpen])

  // Command palette: actions for this version are in the "Bu sayfada" group.
  useContextCommands(
    'model-version',
    version
      ? [
          ...(can.evaluate && version.status !== 'archived'
            ? [
                {
                  id: 'evaluate',
                  label: t('evaluations.run'),
                  hint: `v${version.version_no}`,
                  run: () => setEvaluateOpen(true),
                },
              ]
            : []),
          ...(can.promote && version.status === 'validated'
            ? [
                {
                  id: 'promote-gate',
                  label: twoPerson ? t('palette.requestPromotion') : t('palette.runPromoteGate'),
                  hint: `v${version.version_no}`,
                  run: () => setPromoteOpen(true),
                },
              ]
            : []),
          ...(can.export
            ? [
                {
                  id: 'export',
                  label: t('exports.create'),
                  hint: `v${version.version_no}`,
                  run: () => setExportOpen(true),
                },
              ]
            : []),
          ...(canPublish
            ? [
                {
                  id: 'publish',
                  label: t('exports.publish.title'),
                  hint: `v${version.version_no}`,
                  run: () => setPublishOpen(true),
                },
              ]
            : []),
          {
            id: 'dossier',
            label: t('dossier.tab'),
            hint: `v${version.version_no}`,
            run: () => setTab('dossier'),
          },
        ]
      : null,
  )

  if (versionError && !version)
    return <PageError error={versionError} onRetry={() => void refetch()} className="m-6" asPage />
  if (isLoading || !version) return <LoadingPanel rows={8} className="m-6" />

  const suiteName = (id: string) => suites?.find((suite) => suite.id === id)?.name ?? '—'
  const latestEvaluation =
    completedEvaluations.find((item) => item.suite_id === goldSuiteId) ?? completedEvaluations[0]
  const checkpoint = runCheckpoints?.find((item) => item.id === version.source_checkpoint_id)

  const fileColumns: Column<FileNode>[] = [
    {
      key: 'name',
      header: t('models.filePath'),
      cell: (row) => <span className="font-mono text-2xs">{row.path}</span>,
    },
    {
      key: 'type',
      header: t('exports.target'),
      cell: (row) => <Badge tone="outline">{row.artifact_type ?? '—'}</Badge>,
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
      cell: (row) => <Code>{shortId(row.sha256, 12)}</Code>,
    },
    {
      key: 'download',
      header: '',
      align: 'right',
      cell: (row) => (
        <Button
          size="sm"
          variant="ghost"
          aria-label={`${t('models.downloadCommand')} · ${row.name}`}
          onClick={async () => {
            const result = await api.get<{
              url: string
              curl: string
              large_file_warning: boolean
            }>(`/v1/model-versions/${versionId}/download-url`, {
              path: row.path,
              bucket: row.bucket,
            })
            // The download opens in every case; the command is mentioned only if it was copied.
            const copied = await copyText(result.curl)
            if (result.large_file_warning) toast('warn', t('models.largeFileWarning'))
            else if (copied) toast('ok', t('app.copied'), t('models.downloadCommand'))
            window.open(result.url, '_blank', 'noopener')
          }}
        >
          <Download className="h-3.5 w-3.5" />
        </Button>
      ),
    },
  ]

  const evaluationColumns: Column<EvaluationRunSummary>[] = [
    {
      key: 'suite',
      header: t('flows.evaluate.suite'),
      cell: (row) => (
        <span className="flex items-center gap-2">
          <span className="text-ink">{suiteName(row.suite_id)}</span>
          {row.suite_id === goldSuiteId && <Badge tone="signal">{t('evaluations.goldSet')}</Badge>}
        </span>
      ),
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
        row.baseline_kind ? t(`evaluations.baselines.${row.baseline_kind}` as never) : '—',
    },
    {
      key: 'created',
      header: t('audit.timestamp'),
      align: 'right',
      cell: (row) => <span className="text-2xs">{formatDateTime(row.created_at)}</span>,
    },
  ]

  async function handleValidate() {
    setError(null)
    try {
      await changeStatus.mutateAsync({ id: versionId!, status: 'validated' })
      toast('ok', t('flows.version.validated'))
      void refetch()
    } catch (exception) {
      setError(exception instanceof ApiError ? exception.message : t('errors.unknown'))
    }
  }

  // Archiving does not delete the weights; the version can be moved back to draft
  // (registry.TRANSITIONS: archived -> draft).
  async function handleArchive(target: 'archived' | 'draft') {
    setError(null)
    try {
      await changeStatus.mutateAsync({ id: versionId!, status: target })
      toast('ok', target === 'archived' ? t('models.archive.done') : t('models.archive.restored'))
      setArchiveOpen(false)
      void refetch()
    } catch (exception) {
      setError(exception instanceof ApiError ? exception.message : t('errors.unknown'))
      setArchiveOpen(false)
    }
  }

  async function handlePromote() {
    setError(null)
    if (gate?.requires_override && overrideReason.trim().length === 0) {
      setOverrideTouched(true)
      overrideRef.current?.focus()
      return
    }
    try {
      if (twoPerson) {
        await requestApproval.mutateAsync({
          action: 'model_version.promote',
          model_version_id: versionId!,
          override_reason: overrideReason.trim() || undefined,
        })
        toast('ok', t('enterprise.approvals.requested'), t('enterprise.approvals.requestedHint'))
        setPromoteOpen(false)
        return
      }
      await changeStatus.mutateAsync({
        id: versionId!,
        status: 'promoted',
        reason: overrideReason || undefined,
      })
      toast('ok', t('models.promote'))
      setPromoteOpen(false)
      void refetch()
    } catch (exception) {
      if (exception instanceof ApiError && exception.code === 'two_person_rule') {
        // The rule may have been turned on while this page was open.
        void refetchProject()
        setError(t('enterprise.approvals.ruleActive'))
        return
      }
      setError(exception instanceof ApiError ? exception.message : t('errors.unknown'))
    }
  }

  async function handleExport() {
    setError(null)
    try {
      const config =
        exportTarget === 'gguf' || exportTarget === 'ollama-modelfile'
          ? { quantizations: [quantization] }
          : {}
      await createExport.mutateAsync({
        model_version_id: versionId,
        target: exportTarget,
        config,
      })
      toast('ok', t('exports.started'))
      setExportOpen(false)
    } catch (exception) {
      setError(exception instanceof ApiError ? exception.message : t('errors.unknown'))
    }
  }

  const readiness = readinessItems({
    t,
    version,
    gate,
    gateLoading,
    goldSuiteId,
    evaluations,
    suiteName,
    twoPerson,
    can,
    onEvaluate: () => setEvaluateOpen(true),
    onValidate: handleValidate,
    onDossier: () => setTab('dossier'),
    onExport: () => setExportOpen(true),
  })

  const actionButton = (action: VersionAction, variant: 'primary' | 'secondary') => {
    switch (action) {
      case 'evaluate':
        return (
          <Button key={action} size="sm" variant={variant} onClick={() => setEvaluateOpen(true)}>
            <FlaskConical className="h-3.5 w-3.5" />
            {t('flows.nextSteps.evaluate')}
          </Button>
        )
      case 'validate':
        return (
          <Button
            key={action}
            size="sm"
            variant={variant}
            loading={changeStatus.isPending}
            onClick={handleValidate}
          >
            <CheckCircle2 className="h-3.5 w-3.5" />
            {t('flows.version.validate')}
          </Button>
        )
      case 'promote':
        return (
          <Button key={action} size="sm" variant={variant} onClick={() => setPromoteOpen(true)}>
            <TrendingUp className="h-3.5 w-3.5" />
            {twoPerson ? t('enterprise.approvals.request') : t('models.promote')}
          </Button>
        )
      case 'export':
        return (
          <Button key={action} size="sm" variant={variant} onClick={() => setExportOpen(true)}>
            <PackageOpen className="h-3.5 w-3.5" />
            {t('exports.create')}
          </Button>
        )
    }
  }

  // Secondary actions: the non-primary ones that make sense in this state.
  const secondary: VersionAction[] = (
    [
      version.status !== 'archived' ? 'evaluate' : null,
      version.status === 'validated' ? 'promote' : null,
      'export',
    ] as Array<VersionAction | null>
  ).filter((item): item is VersionAction => item !== null && item !== primaryAction && can[item])

  return (
    <>
      <PageHeader
        title={`${version.model_name ?? t('models.title')} v${version.version_no}`}
        description={version.base_model_name ?? undefined}
        badge={
          <div className="flex items-center gap-1.5">
            <ModelStatusBadge status={version.status} />
            {version.is_mock && <MockBadge />}
          </div>
        }
        actions={
          <>
            <Link to="/app/models">
              <Button size="sm" variant="ghost">
                <ArrowLeft className="h-3.5 w-3.5" />
                {t('app.back')}
              </Button>
            </Link>
            {canPublish && (
              <Button size="sm" variant="ghost" onClick={() => setPublishOpen(true)}>
                <UploadCloud className="h-3.5 w-3.5" />
                {t('exports.publish.title')}
              </Button>
            )}
            {canArchive && version.status !== 'archived' && (
              <Button size="sm" variant="ghost" onClick={() => setArchiveOpen(true)}>
                <Archive className="h-3.5 w-3.5" />
                {t('models.archive.action')}
              </Button>
            )}
            {canEditVersion && version.status === 'archived' && (
              <Button
                size="sm"
                variant="ghost"
                loading={changeStatus.isPending}
                onClick={() => void handleArchive('draft')}
              >
                <ArchiveRestore className="h-3.5 w-3.5" />
                {t('models.archive.restore')}
              </Button>
            )}
            {canDelete && (
              <Button size="sm" variant="ghost" onClick={() => setDeleteOpen(true)}>
                <Trash2 className="h-3.5 w-3.5" />
                {t('models.delete.action')}
              </Button>
            )}
            {secondary.map((action) => actionButton(action, 'secondary'))}
            {primaryAction && actionButton(primaryAction, 'primary')}
          </>
        }
      />
      <PageBody className="space-y-4">
        {version.project_id && (
          <ApprovalBanner projectId={version.project_id} versionId={version.id} />
        )}
        {version.is_mock && <Alert tone="warn">{t('models.mockCannotPromote')}</Alert>}
        {error && <Alert tone="danger">{error}</Alert>}

        <div className="grid items-start gap-4 lg:grid-cols-[1.2fr_1fr]">
          <div className="min-w-0 space-y-4">
            <DecisionPanel
              version={version}
              evaluation={latestEvaluation}
              suiteName={latestEvaluation ? suiteName(latestEvaluation.suite_id) : undefined}
              comparison={gate?.comparison as GateComparison | undefined}
              canEvaluate={can.evaluate && version.status !== 'archived'}
              onEvaluate={() => setEvaluateOpen(true)}
            />
            <LineageBar
              items={[
                {
                  key: 'dataset',
                  label: t('flows.lineage.dataset'),
                  value: sourceJob?.dataset_name ?? null,
                  to: datasetVersion ? `/app/datasets/${datasetVersion.dataset_id}` : undefined,
                },
                {
                  key: 'run',
                  label: t('flows.lineage.run'),
                  value:
                    sourceJob?.name ??
                    (version.source_run_id ? shortId(version.source_run_id) : null),
                  to: sourceJob ? `/app/runs/${sourceJob.id}` : undefined,
                },
                {
                  key: 'checkpoint',
                  label: t('flows.lineage.checkpoint'),
                  value: checkpoint
                    ? `step-${formatNumber(checkpoint.step)}${checkpoint.is_best ? ' ★' : ''}`
                    : version.source_checkpoint_id
                      ? shortId(version.source_checkpoint_id)
                      : null,
                  to: sourceJob ? `/app/runs/${sourceJob.id}` : undefined,
                },
                {
                  key: 'version',
                  label: t('flows.lineage.version'),
                  value: `v${version.version_no}`,
                  current: true,
                },
                {
                  key: 'exports',
                  label: t('flows.lineage.exports'),
                  value: formatNumber(version.export_count),
                  onClick: () => setTab('exports'),
                },
              ]}
            />
          </div>
          <ReadinessChecklist title={t('flows.readiness.title')} items={readiness} />
        </div>

        <Tabs
          active={tab}
          onChange={setTab}
          tabs={[
            { key: 'overview', label: t('app.details') },
            {
              key: 'evaluations',
              label: `${t('evaluations.title')} (${evaluationPage?.total ?? 0})`,
            },
            { key: 'files', label: t('models.files') },
            { key: 'exports', label: t('exports.title') },
            { key: 'card', label: t('models.card') },
            { key: 'dossier', label: t('dossier.tab') },
          ]}
        />

        {tab === 'overview' && (
          <div className="space-y-4">
            <Panel>
              <PanelHeader title={t('app.details')} />
              <PanelBody>
                <KeyValue
                  items={[
                    { label: t('models.version'), value: `v${version.version_no}` },
                    {
                      label: t('infrastructure.status'),
                      value: <ModelStatusBadge status={version.status} />,
                    },
                    { label: t('models.baseModel'), value: version.base_model_name ?? '—' },
                    { label: t('models.license'), value: version.base_model_license ?? '—' },
                    { label: t('audit.timestamp'), value: formatDateTime(version.created_at) },
                    {
                      label: t('models.promote'),
                      value: version.promoted_at ? formatDateTime(version.promoted_at) : '—',
                    },
                    ...(version.notes
                      ? [{ label: t('flows.createVersion.notes'), value: version.notes }]
                      : []),
                  ]}
                />
              </PanelBody>
            </Panel>
            <CollapsiblePanel
              title={t('flows.metrics.all', {
                count: Object.keys(version.metrics_snapshot_json).length,
              })}
              description={t('flows.metrics.allHint')}
            >
              <PanelBody>
                {Object.keys(version.metrics_snapshot_json).length === 0 ? (
                  <EmptyState title={t('app.empty')} />
                ) : (
                  <MetricGroupsTable
                    metrics={version.metrics_snapshot_json}
                    primaryKey={version.primary_metric?.key}
                  />
                )}
              </PanelBody>
            </CollapsiblePanel>
          </div>
        )}

        {tab === 'evaluations' && (
          <Panel>
            <DataTable
              columns={evaluationColumns}
              rows={evaluations}
              rowKey={(row) => row.id}
              onRowClick={(row) => navigate(`/app/evaluations/${row.id}`)}
              empty={
                <EmptyState
                  icon={FlaskConical}
                  title={t('flows.version.notEvaluated')}
                  description={t('flows.version.notEvaluatedHint')}
                  action={
                    can.evaluate && (
                      <Button size="sm" variant="primary" onClick={() => setEvaluateOpen(true)}>
                        {t('flows.nextSteps.evaluate')}
                      </Button>
                    )
                  }
                />
              }
            />
          </Panel>
        )}

        {tab === 'files' && (
          <Panel>
            <PanelHeader
              title={t('models.files')}
              description={files ? formatBytes(files.total_size_bytes) : undefined}
            />
            <DataTable
              columns={fileColumns}
              rows={pagedFiles}
              rowKey={(row) => row.path}
              empty={<EmptyState title={t('app.empty')} />}
            />
            <Pagination {...filePagination} />
          </Panel>
        )}

        {tab === 'exports' && (
          <Panel>
            <DataTable
              columns={[
                {
                  key: 'target',
                  header: t('exports.target'),
                  cell: (row) => (
                    // Deep link: the row's details come open (BUG-ui-17).
                    <Link
                      to={`/app/exports?export=${row.id}`}
                      className="font-mono text-xs text-ink hover:text-signal"
                    >
                      {t(`exports.targets.${row.target}` as never)}
                    </Link>
                  ),
                },
                {
                  key: 'status',
                  header: t('infrastructure.status'),
                  cell: (row) => (
                    <Badge tone="outline">{t(`exports.statuses.${row.status}` as never)}</Badge>
                  ),
                },
                {
                  key: 'created',
                  header: t('audit.timestamp'),
                  align: 'right',
                  cell: (row) => <span className="text-2xs">{formatDateTime(row.created_at)}</span>,
                },
              ]}
              rows={exportJobs?.items ?? []}
              rowKey={(row) => row.id}
              empty={
                <EmptyState
                  title={t('exports.emptyTitle')}
                  description={t('exports.emptyBody')}
                  action={
                    can.export && (
                      <Button size="sm" variant="secondary" onClick={() => setExportOpen(true)}>
                        {t('exports.create')}
                      </Button>
                    )
                  }
                />
              }
            />
          </Panel>
        )}

        {tab === 'dossier' && versionId && <DossierTab versionId={versionId} />}

        {tab === 'card' && versionId && (
          <MarkdownCardPanel
            title={t('models.card')}
            generated={card?.generated_markdown ?? ''}
            edited={card?.edited_markdown ?? null}
            canEdit={canEditVersion}
            onSave={async (markdown) => {
              await api.put(`/v1/model-versions/${versionId}/card`, { edited_markdown: markdown })
              await queryClient.invalidateQueries({ queryKey: queryKeys.modelCard(versionId) })
            }}
          />
        )}
      </PageBody>

      <Dialog
        open={promoteOpen}
        onClose={() => setPromoteOpen(false)}
        title={t('models.promoteGate')}
        size="lg"
        footer={
          <>
            <Button variant="ghost" onClick={() => setPromoteOpen(false)}>
              {t('app.cancel')}
            </Button>
            {/* If the justification is missing, the button is not locked: pressing it marks
                the field and moves focus to it (why it cannot be pressed does not stay silent). */}
            <Button
              variant="primary"
              loading={changeStatus.isPending || requestApproval.isPending}
              disabled={version.status !== 'validated'}
              onClick={handlePromote}
            >
              {twoPerson ? t('enterprise.approvals.request') : t('models.promote')}
            </Button>
          </>
        }
      >
        <div className="space-y-4">
          {twoPerson && (
            <Alert tone="security" title={t('enterprise.approvals.ruleTitle')}>
              {t('enterprise.approvals.ruleHint')}
            </Alert>
          )}
          {version.status === 'draft' && (
            <Alert
              tone="warn"
              title={t('flows.version.draftTitle')}
              actions={
                can.validate && (
                  <Button
                    size="sm"
                    variant="secondary"
                    loading={changeStatus.isPending}
                    onClick={handleValidate}
                  >
                    {t('flows.version.validate')}
                  </Button>
                )
              }
            >
              {t('flows.version.draftHint')}
            </Alert>
          )}
          {error && <Alert tone="danger">{error}</Alert>}
          {gate && (
            // Saying "Engellendi" while offering to pass with a justification was contradictory:
            // a gate passable with a justification uses the warning tone, one that is not uses
            // the error tone.
            <Alert
              tone={gate.allowed ? 'ok' : gate.requires_override ? 'warn' : 'danger'}
              title={
                gate.allowed
                  ? t('models.promoteAllowed')
                  : gate.requires_override
                    ? t('models.promoteNeedsReason')
                    : t('models.promoteBlocked')
              }
            >
              {gateReasonText(gate)}
            </Alert>
          )}
          {/* Evidence gate: which items are missing. The person writing the justification should
              not decide without seeing what they skip. In plain language instead of the raw code
              (`datasheet.cleaning`), with a link to where it is completed. */}
          {gate?.dossier && gate.dossier.complete === false && (
            <Alert tone="warn" title={t('dossier.gateTitle')}>
              {t('dossier.gateHint')}
              <DossierGapList
                gaps={gate.dossier.gaps}
                datasetId={datasetVersion?.dataset_id ?? null}
                jobId={sourceRun?.job_id ?? null}
                onDeclarations={() => {
                  setPromoteOpen(false)
                  setTab('dossier')
                }}
                onEvaluate={
                  can.evaluate
                    ? () => {
                        setPromoteOpen(false)
                        setEvaluateOpen(true)
                      }
                    : () => {
                        setPromoteOpen(false)
                        setTab('evaluations')
                      }
                }
              />
            </Alert>
          )}
          {/* The comparison is now a readable table (R12a), not a JSON dump. */}
          {gate?.comparison && Object.keys(gate.comparison).length > 0 && (
            <PromoteComparisonTable comparison={gate.comparison as GateComparison} />
          )}
          {gate?.requires_override && (
            <Field
              label={t('models.overrideReason')}
              hint={t('models.overrideHint')}
              required
              error={
                overrideTouched && !overrideReason.trim() ? t('models.overrideRequired') : undefined
              }
            >
              <Textarea
                ref={overrideRef}
                value={overrideReason}
                onChange={(event) => setOverrideReason(event.target.value)}
                onBlur={() => setOverrideTouched(true)}
                aria-invalid={overrideTouched && !overrideReason.trim()}
                rows={3}
                className="font-sans text-sm"
              />
            </Field>
          )}
          {gate && !gate.allowed && !gate.requires_override && (
            <Alert tone="danger">
              <ShieldAlert className="mr-1 inline h-3.5 w-3.5" />
              {gateReasonText(gate)}
            </Alert>
          )}
        </div>
      </Dialog>

      <Dialog
        open={archiveOpen}
        onClose={() => setArchiveOpen(false)}
        title={t('models.archive.title', {
          name: `${version.model_name ?? ''} v${version.version_no}`,
        })}
        description={t('models.archive.description')}
        footer={
          <>
            <Button variant="ghost" onClick={() => setArchiveOpen(false)}>
              {t('app.cancel')}
            </Button>
            <Button
              variant="primary"
              loading={changeStatus.isPending}
              onClick={() => void handleArchive('archived')}
            >
              <Archive className="h-3.5 w-3.5" />
              {t('models.archive.confirm')}
            </Button>
          </>
        }
      >
        {version.status === 'promoted' && (
          <Alert tone="warn">{t('models.archive.promotedWarning')}</Alert>
        )}
      </Dialog>

      <ConfirmDeleteDialog
        open={deleteOpen}
        onClose={() => setDeleteOpen(false)}
        title={t('models.delete.title', {
          name: `${version.model_name ?? ''} v${version.version_no}`,
        })}
        description={t('models.delete.description')}
        expectedName={`${version.model_name ?? ''} v${version.version_no}`}
        loading={deleteVersion.isPending}
        onConfirm={async (confirmName, reason) => {
          // A refused delete keeps the dialog open: the reason names what still uses
          // the version (exports, evaluations, trainings, a RAG index, an approval).
          try {
            await deleteVersion.mutateAsync({
              id: version.id,
              confirmName,
              reason: reason || undefined,
            })
            toast('ok', t('models.delete.done'))
            setDeleteOpen(false)
            navigate('/app/models')
          } catch (exception) {
            toast('danger', exception instanceof ApiError ? exception.message : t('errors.unknown'))
          }
        }}
      />

      <Dialog
        open={exportOpen}
        onClose={() => setExportOpen(false)}
        title={t('exports.create')}
        size="lg"
        footer={
          <>
            <Button variant="ghost" onClick={() => setExportOpen(false)}>
              {t('app.cancel')}
            </Button>
            <Button variant="primary" loading={createExport.isPending} onClick={handleExport}>
              {t('app.create')}
            </Button>
          </>
        }
      >
        <div className="space-y-4">
          {/* The rejection reason is inside the dialog: since the dialog stayed open, the warning
              on the page stayed behind the overlay and the user saw nothing. */}
          {error && <Alert tone="danger">{error}</Alert>}
          <Field label={t('exports.target')} required>
            <Select value={exportTarget} onChange={(event) => setExportTarget(event.target.value)}>
              {/* A target that does not work in this installation cannot be selected (the server
                  would reject it anyway). */}
              {exportTargets.map((target) => (
                <option
                  key={target.target}
                  value={target.target}
                  disabled={target.available === false}
                >
                  {translated(`exports.targets.${target.target}`, target.name)}
                  {target.available === false ? ` · ${t('exports.unavailableHere')}` : ''}
                </option>
              ))}
            </Select>
          </Field>
          {selectedTarget?.description && (
            <p className="text-xs text-ink-muted" data-testid="export-target-description">
              {translated(
                `exports.targetDescriptions.${selectedTarget.target}`,
                selectedTarget.description,
              )}
            </p>
          )}
          {(exportTarget === 'gguf' || exportTarget === 'ollama-modelfile') && (
            <Field label={t('exports.quantizations')} required>
              <Select
                value={quantization}
                onChange={(event) => setQuantization(event.target.value)}
              >
                {['F16', 'Q8_0', 'Q5_K_M', 'Q4_K_M'].map((value) => (
                  <option key={value} value={value}>
                    {value}
                  </option>
                ))}
              </Select>
            </Field>
          )}
          {selectedTarget?.available === false && (
            <Alert tone="warn">
              {t('errors.target_not_supported_on_host', { target: selectedTarget.target })}
            </Alert>
          )}
          {selectedTarget?.requires_gpu && <Alert tone="info">{t('exports.requiresGpu')}</Alert>}
        </div>
      </Dialog>

      <PublishToHubDialog
        open={publishOpen}
        onClose={() => setPublishOpen(false)}
        versionId={version.id}
        defaultRepoName={version.model_name ?? undefined}
        twoPerson={twoPerson}
      />

      <StartEvaluationDialog
        open={evaluateOpen}
        onClose={() => setEvaluateOpen(false)}
        projectId={version.project_id}
        versionId={version.id}
        targetLabel={`${version.model_name ?? ''} v${version.version_no}`}
        preferredSuiteId={goldSuiteId}
      />
    </>
  )
}

/* ------------------------------ Helpers ------------------------------ */

/** Compliance file missing code (`dataset.license`) -> i18n key (`dataset_license`). */
function gapItemKey(code: string): string {
  return `models.gateGaps.items.${code.replace(/\./g, '_')}`
}

const gapLinkClass = 'text-2xs font-medium text-signal hover:underline'

/**
 * Compliance file gaps at the promote gate, in plain language and with a link to
 * where they are completed (BUG-ui-7). The raw codes (`datasheet.cleaning`) used to
 * be written one by one; datasheet and declaration questions are grouped.
 */
function DossierGapList({
  gaps,
  datasetId,
  jobId,
  onDeclarations,
  onEvaluate,
}: {
  gaps: string[]
  datasetId: string | null
  jobId: string | null
  onDeclarations: () => void
  onEvaluate: () => void
}) {
  const { t } = useTranslation()
  const byPrefix = (prefix: string) =>
    gaps.filter((gap) => gap.startsWith(prefix)).map((gap) => gap.slice(prefix.length))
  const datasheet = byPrefix('datasheet.')
  const declarations = byPrefix('declarations.')
  const others = gaps.filter(
    (gap) => !gap.startsWith('datasheet.') && !gap.startsWith('declarations.'),
  )

  function action(code: string): ReactNode {
    if (code.startsWith('dataset.') && datasetId) {
      return (
        <Link to={`/app/datasets/${datasetId}`} className={gapLinkClass}>
          {t('models.gateGaps.open.dataset')}
        </Link>
      )
    }
    if ((code.startsWith('run.') || code.startsWith('training_')) && jobId) {
      return (
        <Link
          to={`/app/runs/${jobId}${code.startsWith('run.') ? '?tab=report' : ''}`}
          className={gapLinkClass}
        >
          {t('models.gateGaps.open.run')}
        </Link>
      )
    }
    if (code.startsWith('evaluation.')) {
      return (
        <button type="button" className={gapLinkClass} onClick={onEvaluate}>
          {t('models.gateGaps.open.evaluate')}
        </button>
      )
    }
    return null
  }

  return (
    <ul className="mt-2 space-y-2" data-testid="dossier-gaps">
      {datasheet.length > 0 && (
        <li className="space-y-0.5">
          <p className="text-ink">
            {t('models.gateGaps.datasheet')}:{' '}
            {datasheet
              .map((key) => t(`models.gateGaps.datasheetQuestions.${key}`, { defaultValue: key }))
              .join(', ')}
          </p>
          {datasetId && (
            <Link to={`/app/datasets/${datasetId}?tab=datasheet`} className={gapLinkClass}>
              {t('models.gateGaps.open.datasheet')}
            </Link>
          )}
        </li>
      )}
      {declarations.length > 0 && (
        <li className="space-y-0.5">
          <p className="text-ink">
            {t('models.gateGaps.declarations')}:{' '}
            {declarations
              .map((key) => t(`models.gateGaps.declarationQuestions.${key}`, { defaultValue: key }))
              .join(', ')}
          </p>
          <button type="button" className={gapLinkClass} onClick={onDeclarations}>
            {t('models.gateGaps.open.declarations')}
          </button>
        </li>
      )}
      {others.map((code) => (
        <li key={code} className="flex flex-wrap items-baseline gap-x-2">
          <span className="text-ink">
            {t(gapItemKey(code), { defaultValue: t('models.gateGaps.unknown', { code }) })}
          </span>
          {action(code)}
        </li>
      ))}
    </ul>
  )
}

function DecisionPanel({
  version,
  evaluation,
  suiteName,
  comparison,
  canEvaluate,
  onEvaluate,
}: {
  version: ModelVersionDetail
  evaluation: EvaluationRunSummary | undefined
  suiteName: string | undefined
  comparison: GateComparison | undefined
  canEvaluate: boolean
  onEvaluate: () => void
}) {
  const { t } = useTranslation()
  const primary = version.primary_metric
  return (
    <Panel data-testid="decision">
      <PanelHeader title={t('flows.decision.title')} />
      <PanelBody className="space-y-4">
        <div className="grid gap-4 sm:grid-cols-2">
          <div>
            <p className="label-caps">{t('flows.decision.training')}</p>
            {primary ? (
              <>
                <p className="metric-value mt-1 text-signal">{formatDecimal(primary.value, 4)}</p>
                <p className="mt-0.5 font-mono text-2xs text-ink-muted">
                  {metricLabel(primary.key)} ·{' '}
                  {primary.lower_is_better
                    ? t('flows.metrics.lowerBetter')
                    : t('flows.metrics.higherBetter')}
                </p>
              </>
            ) : (
              <p className="mt-1 text-sm text-ink-faint">{t('runDetail.notMeasured')}</p>
            )}
          </div>
          <div>
            <p className="label-caps">{t('flows.decision.evaluation')}</p>
            {evaluation ? (
              <>
                {evaluation.headline_metric ? (
                  <p className="metric-value mt-1">
                    {formatDecimal(evaluation.headline_metric.value, 4)}
                  </p>
                ) : (
                  <p className="mt-1 text-sm text-ink-faint">{t('runDetail.notMeasured')}</p>
                )}
                <p className="mt-0.5 text-2xs text-ink-muted">
                  {evaluation.headline_metric && (
                    <>
                      <span className="font-mono">
                        {metricLabel(evaluation.headline_metric.key)}
                      </span>
                      {' · '}
                    </>
                  )}
                  <Link to={`/app/evaluations/${evaluation.id}`} className="hover:text-signal">
                    {suiteName}
                  </Link>
                  {' · '}
                  {formatRelative(evaluation.finished_at ?? evaluation.created_at)}
                </p>
              </>
            ) : (
              <div className="mt-1 space-y-2">
                <p className="text-sm text-ink-faint">{t('flows.version.notEvaluated')}</p>
                {canEvaluate && (
                  <Button size="sm" variant="secondary" onClick={onEvaluate}>
                    <FlaskConical className="h-3.5 w-3.5" />
                    {t('flows.decision.evaluateGold')}
                  </Button>
                )}
              </div>
            )}
          </div>
        </div>
        {comparison?.primary_metric &&
          comparison.incumbent != null &&
          // Comparing the live version with itself says nothing.
          comparison.incumbent_version_no !== version.version_no && (
            <div className="space-y-1.5">
              <p className="label-caps">{t('flows.decision.vsIncumbent')}</p>
              <PromoteComparisonTable comparison={comparison} />
            </div>
          )}
      </PanelBody>
    </Panel>
  )
}

interface LineageItem {
  key: string
  label: string
  value: ReactNode | null
  to?: string
  onClick?: () => void
  current?: boolean
}

function LineageBar({ items }: { items: LineageItem[] }) {
  const { t } = useTranslation()
  return (
    <nav aria-label={t('models.lineage')} className="panel px-4 py-3" data-testid="lineage">
      <ol className="flex flex-wrap items-center gap-x-2 gap-y-2 text-xs">
        <li className="label-caps mr-1">{t('models.lineage')}</li>
        {items.map((item, index) => {
          const body = (
            <span className="flex flex-col leading-tight">
              <span className="text-2xs text-ink-faint">{item.label}</span>
              <span className="font-mono text-ink">{item.value ?? '—'}</span>
            </span>
          )
          return (
            <Fragment key={item.key}>
              {index > 0 && (
                <li aria-hidden>
                  <ChevronRight className="h-3.5 w-3.5 text-ink-faint" />
                </li>
              )}
              <li aria-current={item.current ? 'page' : undefined}>
                {item.to && item.value ? (
                  <Link
                    to={item.to}
                    className="block rounded-sm px-1.5 py-0.5 underline decoration-line-strong decoration-dotted underline-offset-4 hover:bg-surface-raised hover:text-signal"
                  >
                    {body}
                  </Link>
                ) : item.onClick ? (
                  <button
                    type="button"
                    onClick={item.onClick}
                    className="block rounded-sm px-1.5 py-0.5 text-left hover:bg-surface-raised"
                  >
                    {body}
                  </button>
                ) : (
                  <span
                    className={
                      item.current
                        ? 'block rounded-sm bg-signal/10 px-1.5 py-0.5'
                        : 'block px-1.5 py-0.5'
                    }
                  >
                    {body}
                  </span>
                )}
              </li>
            </Fragment>
          )
        })}
      </ol>
    </nav>
  )
}
