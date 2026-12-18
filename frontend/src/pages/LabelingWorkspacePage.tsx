import { useQuery } from '@tanstack/react-query'
import { ArrowLeft, Download, FileUp, SkipForward, Upload } from 'lucide-react'
import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { useTranslation } from 'react-i18next'
import { Link, useNavigate, useParams } from 'react-router-dom'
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
  Progress,
  Textarea,
  toast,
} from '@/components/ui'
import { useLabelProject, useNextLabelTask } from '@/hooks/queries'
import { ApiError, api } from '@/lib/api'
import { formatPercent } from '@/lib/format'
import { cn } from '@/lib/utils'
import { useAuthStore } from '@/store/auth'

export default function LabelingWorkspacePage() {
  const { t } = useTranslation()
  const { labelProjectId } = useParams<{ labelProjectId: string }>()
  const {
    data: project,
    error: projectError,
    refetch: refetchProject,
  } = useLabelProject(labelProjectId)
  const [afterIndex, setAfterIndex] = useState<number | undefined>(undefined)
  // Labeling needs `labeling:annotate`; export/import and agreement calculation `labeling:manage`.
  const canAnnotate = useAuthStore((state) => state.can('labeling:annotate', project?.project_id))
  const canManage = useAuthStore((state) => state.can('labeling:manage', project?.project_id))
  const {
    data: task,
    error: taskError,
    refetch: refetchTask,
    isLoading,
  } = useNextLabelTask(labelProjectId, afterIndex, Boolean(project) && canAnnotate)

  const [selected, setSelected] = useState<string[]>([])
  const [transcript, setTranscript] = useState('')
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const startedAt = useRef(Date.now())

  const isTextClassification = project?.kind === 'text-classification'
  const navigate = useNavigate()
  const [agreementBusy, setAgreementBusy] = useState(false)

  /** Judge agreement (kappa) with human scores is computed and written to the source evaluation. */
  async function computeAgreement() {
    if (!project) return
    setAgreementBusy(true)
    setError(null)
    try {
      const report = await api.post<{ kappa: number | null }>(
        `/v1/labeling/projects/${project.id}/judge-agreement`,
      )
      toast(
        'ok',
        t('labeling.judgeAgreementDone', {
          kappa: report.kappa === null ? '—' : report.kappa.toFixed(3),
        }),
      )
      if (project.source_eval_run_id) navigate(`/app/evaluations/${project.source_eval_run_id}`)
    } catch (exception) {
      setError(exception instanceof ApiError ? exception.message : t('errors.unknown'))
    } finally {
      setAgreementBusy(false)
    }
  }
  const labels = useMemo(() => project?.label_schema_json.labels ?? [], [project])
  const multiLabel = Boolean(project?.label_schema_json.multi_label)
  // Judge reference: the human scores on the same scale WITHOUT SEEING the judge's score.
  const isJudge = project?.kind === 'judge-score'
  const scores = useMemo(() => {
    const [low, high] = project?.label_schema_json.scale ?? [1, 5]
    return Array.from(
      { length: Math.max(0, (high ?? 5) - (low ?? 1) + 1) },
      (_, i) => (low ?? 1) + i,
    )
  }, [project])
  const [score, setScore] = useState<number | null>(null)
  // The uncertain flag also needs a valid answer (server rule); same condition as saving.
  const answerMissing =
    (isTextClassification && selected.length === 0) || (isJudge && score === null)

  useEffect(() => {
    setSelected([])
    setScore(null)
    setTranscript(String(task?.payload_json.text ?? ''))
    startedAt.current = Date.now()
  }, [task?.id, task?.payload_json.text])

  const submit = useCallback(
    async (uncertain: boolean) => {
      if (!task) return
      setBusy(true)
      setError(null)
      try {
        const value = isTextClassification
          ? { labels: selected }
          : isJudge
            ? { score }
            : { text: transcript }
        await api.post(`/v1/labeling/tasks/${task.id}/annotate`, {
          value,
          duration_ms: Date.now() - startedAt.current,
          is_uncertain: uncertain,
        })
        setAfterIndex(task.order_index)
        await Promise.all([refetchTask(), refetchProject()])
      } catch (exception) {
        setError(exception instanceof ApiError ? exception.message : t('errors.unknown'))
      } finally {
        setBusy(false)
      }
    },
    [
      task,
      selected,
      score,
      transcript,
      isTextClassification,
      isJudge,
      refetchTask,
      refetchProject,
      t,
    ],
  )

  const skip = useCallback(async () => {
    if (!task) return
    setError(null)
    // A rejected skip (e.g. the task was assigned to someone else) is visible; the rejection
    // used to go uncaught and "Atla" and the S shortcut silently did nothing.
    try {
      await api.post(`/v1/labeling/tasks/${task.id}/skip`)
      setAfterIndex(task.order_index)
      await Promise.all([refetchTask(), refetchProject()])
    } catch (exception) {
      setError(exception instanceof ApiError ? exception.message : t('errors.unknown'))
    }
  }, [task, refetchTask, refetchProject, t])

  // Keyboard shortcuts (Section 10.1): 1-9 label, Enter save, S skip, U uncertain.
  useEffect(() => {
    function handler(event: KeyboardEvent) {
      if (event.target instanceof HTMLTextAreaElement || event.target instanceof HTMLInputElement) {
        if (event.key !== 'Enter' || !event.ctrlKey) return
      }
      if (/^[0-9]$/.test(event.key) && isJudge) {
        const value = Number(event.key) === 0 ? 10 : Number(event.key)
        if (!scores.includes(value)) return
        event.preventDefault()
        setScore(value)
      } else if (/^[1-9]$/.test(event.key) && isTextClassification) {
        const index = Number(event.key) - 1
        const label = labels[index]
        if (!label) return
        event.preventDefault()
        setSelected((previous) =>
          multiLabel
            ? previous.includes(label)
              ? previous.filter((item) => item !== label)
              : [...previous, label]
            : [label],
        )
      } else if (event.key === 'Enter') {
        event.preventDefault()
        if (!answerMissing) void submit(false)
      } else if (event.key.toLowerCase() === 's') {
        event.preventDefault()
        void skip()
      } else if (event.key.toLowerCase() === 'u') {
        event.preventDefault()
        if (!answerMissing) void submit(true)
      }
    }
    if (!task) return
    window.addEventListener('keydown', handler)
    return () => window.removeEventListener('keydown', handler)
  }, [labels, multiLabel, isTextClassification, isJudge, scores, submit, skip, answerMissing, task])

  async function exportDatasetVersion() {
    try {
      await api.post(`/v1/labeling/projects/${labelProjectId}/export/dataset-version`)
      toast('ok', t('labeling.exported'))
      void refetchProject()
    } catch (exception) {
      toast('danger', exception instanceof ApiError ? exception.message : t('errors.unknown'))
    }
  }

  async function exportLabelStudio() {
    // A rejected download (permission, server error) is reported; it used to go uncaught.
    try {
      const payload = await api.get<unknown>(
        `/v1/labeling/projects/${labelProjectId}/export/label-studio`,
      )
      const blob = new Blob([JSON.stringify(payload, null, 2)], { type: 'application/json' })
      const url = URL.createObjectURL(blob)
      const link = document.createElement('a')
      link.href = url
      link.download = `label-studio-${labelProjectId}.json`
      link.click()
      URL.revokeObjectURL(url)
    } catch (exception) {
      toast('danger', exception instanceof ApiError ? exception.message : t('errors.unknown'))
    }
  }

  async function importLabelStudio(file: File) {
    let tasks: unknown
    try {
      tasks = JSON.parse(await file.text())
    } catch {
      tasks = null
    }
    // A broken or non-list file is reported with its reason instead of "beklenmeyen hata".
    if (!Array.isArray(tasks)) {
      toast('danger', t('labeling.importInvalid'))
      return
    }
    try {
      const result = await api.post<{ imported: number }>(
        `/v1/labeling/projects/${labelProjectId}/import/label-studio`,
        { tasks },
      )
      toast('ok', t('labeling.imported', { count: result.imported }))
      void refetchProject()
      void refetchTask()
    } catch (exception) {
      toast('danger', exception instanceof ApiError ? exception.message : t('errors.unknown'))
    }
  }

  if (projectError && !project)
    return (
      <PageError
        error={projectError}
        onRetry={() => void refetchProject()}
        className="m-6"
        asPage
      />
    )
  if (!project) return <LoadingPanel rows={6} className="m-6" />

  // A judge project does not produce a dataset version; its result is written to the
  // evaluation via the agreement calculation.
  const primaryAction =
    project.kind === 'judge-score' ? (
      <Button
        size="sm"
        variant="primary"
        loading={agreementBusy}
        onClick={() => void computeAgreement()}
      >
        {t('labeling.judgeAgreementCompute')}
      </Button>
    ) : (
      <Button size="sm" variant="primary" onClick={exportDatasetVersion}>
        <Upload className="h-3.5 w-3.5" />
        {t('labeling.exportDataset')}
      </Button>
    )

  return (
    <>
      <PageHeader
        title={project.name}
        description={t(`labeling.kinds.${project.kind}`)}
        badge={
          <Badge tone="outline">
            {project.status === 'active' ||
            project.status === 'completed' ||
            project.status === 'archived'
              ? t(`labeling.statuses.${project.status}`)
              : project.status}
          </Badge>
        }
        actions={
          <>
            <Link to="/app/labeling">
              <Button size="sm" variant="ghost">
                <ArrowLeft className="h-3.5 w-3.5" />
                {t('app.back')}
              </Button>
            </Link>
            <Button size="sm" variant="ghost" onClick={exportLabelStudio}>
              <Download className="h-3.5 w-3.5" />
              {t('labeling.exportLabelStudio')}
            </Button>
            {canManage && (
              <label className="inline-flex h-8 cursor-pointer items-center gap-2 rounded-panel px-3 text-xs text-ink-muted transition-colors hover:bg-surface-raised hover:text-ink">
                <FileUp className="h-3.5 w-3.5" />
                {t('labeling.importLabelStudio')}
                <input
                  type="file"
                  accept="application/json"
                  className="sr-only"
                  onChange={(event) => {
                    const file = event.target.files?.[0]
                    // So the same file can be fixed and picked again (else no change event).
                    event.target.value = ''
                    if (file) void importLabelStudio(file)
                  }}
                />
              </label>
            )}
            {canManage && primaryAction}
          </>
        }
      />
      <PageBody className="mx-auto max-w-4xl space-y-4">
        {/* The guideline is AT THE TOP and open. An unwritten guideline is a DIFFERENT
            guideline in each annotator's head; this is the most common source of
            inconsistency between labels. */}
        {project.guideline_md && (
          <details className="panel px-4 py-3" open>
            <summary className="cursor-pointer text-xs font-medium text-ink">
              {t('labeling.guideline')}
            </summary>
            <div className="mt-2 whitespace-pre-wrap text-xs leading-relaxed text-ink-muted">
              {project.guideline_md}
            </div>
          </details>
        )}

        <Panel>
          <PanelBody className="space-y-2">
            <div className="flex items-center justify-between text-xs">
              <span className="text-ink-muted">{t('labeling.progress')}</span>
              <span className="font-mono text-ink">
                {project.progress.annotated} / {project.progress.total} ·{' '}
                {formatPercent(project.progress.progress)}
              </span>
            </div>
            <Progress value={project.progress.progress * 100} tone="signal" />
            <div className="flex flex-wrap gap-3 text-2xs text-ink-faint">
              <span>
                {t('labeling.skipped')}: {project.progress.counts.skipped ?? 0}
              </span>
              <span>
                {t('labeling.uncertain')}: {project.progress.counts.uncertain ?? 0}
              </span>
              <span>
                {t('labeling.remaining')}: {project.progress.counts.pending ?? 0}
              </span>
            </div>

            {/* Gold sample hit rate. What is measured is not the annotator's attention
                but whether the GUIDELINE is understandable. */}
            {project.progress.golden?.measured && (
              <div className="flex flex-wrap items-center gap-3 border-t border-line/50 pt-2 text-2xs">
                <span className="text-ink-faint">{t('labeling.goldenAccuracy')}</span>
                <Badge
                  tone={(project.progress.golden.accuracy ?? 0) >= 0.9 ? 'ok' : 'warn'}
                  title={t('labeling.goldenHint')}
                >
                  {formatPercent(project.progress.golden.accuracy)} ·{' '}
                  {project.progress.golden.correct}/{project.progress.golden.answered}
                </Badge>
                {(project.progress.golden.misses?.length ?? 0) > 0 && (
                  <span className="text-warn" title={t('labeling.goldenMissesHint')}>
                    {t('labeling.goldenMisses', {
                      indices: project.progress.golden
                        .misses!.map((miss) => `#${miss.order_index + 1}`)
                        .join(', '),
                    })}
                  </span>
                )}
              </div>
            )}
          </PanelBody>
        </Panel>

        {error && <Alert tone="danger">{error}</Alert>}

        {!canAnnotate ? (
          <Alert tone="info">
            {t('errors.permission_denied', { permission: t('permissions.labeling.annotate') })}
          </Alert>
        ) : taskError ? (
          <PageError error={taskError} onRetry={() => void refetchTask()} />
        ) : isLoading ? (
          <LoadingPanel rows={4} />
        ) : !task ? (
          <Panel>
            <EmptyState title={t('labeling.allDone')} action={canManage && primaryAction} />
          </Panel>
        ) : (
          <Panel>
            <PanelHeader
              title={`#${task.order_index + 1}`}
              description={t('labeling.shortcutHint')}
            />
            <PanelBody className="space-y-4">
              {isJudge ? (
                <>
                  {project.label_schema_json.criterion && (
                    <p className="text-xs text-ink">
                      <span className="label-caps mr-2">{t('labeling.judgeCriterion')}</span>
                      {project.label_schema_json.criterion}
                    </p>
                  )}
                  {(
                    [
                      ['labeling.judgeQuestion', task.payload_json.text],
                      ['labeling.judgeReference', task.payload_json.reference],
                      ['labeling.judgeAnswer', task.payload_json.answer],
                    ] as const
                  ).map(([key, text]) => (
                    <div key={key}>
                      <p className="label-caps">{t(key)}</p>
                      <p className="mt-1 whitespace-pre-wrap rounded-panel border border-line bg-surface-sunken p-3 font-mono text-xs leading-relaxed text-ink">
                        {String(text ?? '')}
                      </p>
                    </div>
                  ))}
                  <div
                    className="flex flex-wrap gap-2"
                    role="group"
                    aria-label={t('labeling.judgeScore')}
                  >
                    {scores.map((value) => (
                      <button
                        key={value}
                        aria-pressed={score === value}
                        onClick={() => setScore(value)}
                        className={cn(
                          'min-w-10 rounded-panel border px-3 py-2 font-mono text-sm transition-colors',
                          score === value
                            ? 'border-signal bg-signal/15 text-signal'
                            : 'border-line bg-surface-sunken text-ink-muted hover:border-line-strong',
                        )}
                      >
                        {value}
                      </button>
                    ))}
                  </div>
                </>
              ) : isTextClassification ? (
                <>
                  <div className="rounded-panel border border-line bg-surface-sunken p-4">
                    <p className="whitespace-pre-wrap font-mono text-xs leading-relaxed text-ink">
                      {task.payload_json.text}
                    </p>
                  </div>
                  {task.payload_json.existing_label && (
                    <p className="text-2xs text-ink-faint">
                      {t('evaluations.trueLabel')}: {String(task.payload_json.existing_label)}
                    </p>
                  )}
                  <div className="flex flex-wrap gap-2">
                    {labels.map((label, index) => (
                      <button
                        key={label}
                        onClick={() =>
                          setSelected((previous) =>
                            multiLabel
                              ? previous.includes(label)
                                ? previous.filter((item) => item !== label)
                                : [...previous, label]
                              : [label],
                          )
                        }
                        className={cn(
                          'flex items-center gap-2 rounded-panel border px-3 py-2 text-xs transition-colors',
                          selected.includes(label)
                            ? 'border-signal bg-signal/15 text-signal'
                            : 'border-line bg-surface-sunken text-ink-muted hover:border-line-strong',
                        )}
                      >
                        {index < 9 && (
                          <kbd className="rounded-sm border border-line bg-surface px-1 font-mono text-2xs">
                            {index + 1}
                          </kbd>
                        )}
                        {label}
                      </button>
                    ))}
                  </div>
                </>
              ) : (
                <>
                  {task.payload_json.audio_path && (
                    <div className="rounded-panel border border-line bg-surface-sunken p-3">
                      <p className="label-caps">{t('labeling.play')}</p>
                      <p className="mt-1 font-mono text-2xs text-ink-muted">
                        {task.payload_json.audio_path}
                      </p>
                      <TaskAudio taskId={task.id} />
                    </div>
                  )}
                  <div>
                    <p className="label-caps">{t('labeling.originalTranscript')}</p>
                    <p className="mt-1 rounded-panel border border-line bg-surface-sunken p-3 font-mono text-2xs text-ink-faint">
                      {task.payload_json.text}
                    </p>
                  </div>
                  <Textarea
                    value={transcript}
                    onChange={(event) => setTranscript(event.target.value)}
                    rows={4}
                    aria-label={t('labeling.transcript')}
                  />
                </>
              )}

              <div className="flex flex-wrap items-center gap-2 border-t border-line pt-4">
                <Button
                  variant="primary"
                  loading={busy}
                  disabled={answerMissing}
                  onClick={() => submit(false)}
                >
                  {t('labeling.annotate')}
                  <kbd className="ml-1 rounded-sm border border-white/20 px-1 font-mono text-2xs">
                    ↵
                  </kbd>
                </Button>
                <Button
                  variant="secondary"
                  disabled={busy || answerMissing}
                  onClick={() => submit(true)}
                >
                  {t('labeling.markUncertain')}
                  <kbd className="ml-1 rounded-sm border border-line px-1 font-mono text-2xs">
                    U
                  </kbd>
                </Button>
                <Button variant="ghost" onClick={skip}>
                  <SkipForward className="h-3.5 w-3.5" />
                  {t('labeling.skip')}
                  <kbd className="ml-1 rounded-sm border border-line px-1 font-mono text-2xs">
                    S
                  </kbd>
                </Button>
              </div>
            </PanelBody>
          </Panel>
        )}
      </PageBody>
    </>
  )
}

/**
 * `<audio src>` cannot send an Authorization header: the API's redirecting endpoint
 * would return 401. A time-limited URL is fetched with credentials; the player reads
 * directly from S3.
 */
function TaskAudio({ taskId }: { taskId: string }) {
  const { t } = useTranslation()
  const { data, error } = useQuery({
    queryKey: ['label-task-audio', taskId],
    queryFn: ({ signal }) =>
      api.get<{ url: string; expires_in: number }>(
        `/v1/labeling/tasks/${taskId}/audio-url`,
        undefined,
        signal,
      ),
    // The URL is renewed before it expires.
    staleTime: 4 * 60_000,
    refetchInterval: (query) =>
      query.state.data ? Math.max(60, query.state.data.expires_in - 60) * 1000 : false,
  })
  if (error) {
    return (
      <p className="mt-2 text-2xs text-danger">
        {error instanceof ApiError ? error.message : t('labeling.audioUnavailable')}
      </p>
    )
  }
  return (
    <audio controls className="mt-2 w-full" src={data?.url}>
      <track kind="captions" />
    </audio>
  )
}
