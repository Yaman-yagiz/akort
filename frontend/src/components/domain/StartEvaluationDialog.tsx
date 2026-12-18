import { PlayCircle } from 'lucide-react'
import { useMemo, useState } from 'react'
import { useTranslation } from 'react-i18next'
import { Link, useNavigate } from 'react-router-dom'
import {
  Alert,
  Badge,
  Button,
  Dialog,
  Field,
  Select,
  SegmentedControl,
  toast,
} from '@/components/ui'
import {
  useInferenceSessions,
  useModelVersion,
  useModels,
  useRegistry,
  useStartEvaluation,
  useSuites,
} from '@/hooks/queries'
import { ApiError } from '@/lib/api'
import type { Uuid } from '@/lib/types'
import {
  BASELINES,
  defaultBaseline,
  recommendSuite,
  supportsClassBaselines,
  type Baseline,
} from './lifecycle'

interface Props {
  open: boolean
  onClose: () => void
  projectId: Uuid | null | undefined
  /** Fixed target: a model version... */
  versionId?: Uuid | null
  /** ...or a checkpoint (without a version)... */
  checkpointId?: Uuid | null
  /** ...or a ready inference session (predictions from the session's endpoint). */
  inferenceSessionId?: Uuid | null
  /** Readable name of the fixed target ("model v2", "step-150"). */
  targetLabel?: string
  /** Task type of the target; if unknown, read from the selected version's model. */
  taskType?: string | null
  /** Set to preselect (e.g. the promotion gate's gold set). */
  preferredSuiteId?: Uuid | null
}

/**
 * "Degerlendirme baslat" (start evaluation) dialog (R3).
 *
 * The API existed (`POST /v1/evaluation-runs`) but no button in the UI called
 * it. Suggested defaults are preselected: the gold set matching the task type,
 * a baseline fitting the domain. Judge and quantization are SET settings; here
 * they are only shown, not changed.
 */
export function StartEvaluationDialog(props: Props) {
  // Nothing is requested while closed; every opening starts with a clean form.
  if (!props.open) return null
  return <StartEvaluationForm {...props} />
}

/** Tasks that can be measured with a session target (server: SESSION_EVALUABLE_TASKS). */
const SESSION_TASKS = new Set(['llm-sft'])

type TargetKind = 'version' | 'session'

function StartEvaluationForm({
  onClose,
  projectId,
  versionId: fixedVersionId,
  checkpointId,
  inferenceSessionId,
  targetLabel,
  taskType: fixedTaskType,
  preferredSuiteId,
}: Props) {
  const { t } = useTranslation()
  const navigate = useNavigate()
  const start = useStartEvaluation()
  const fixedTarget = Boolean(fixedVersionId || checkpointId || inferenceSessionId)
  const [targetKind, setTargetKind] = useState<TargetKind>('version')
  // Sessions are read for both target and judge selection (also with a fixed target).
  const { data: sessionPage } = useInferenceSessions(projectId)
  const allReady = (Array.isArray(sessionPage?.items) ? sessionPage.items : []).filter(
    (row) => row.status === 'ready',
  )
  const readySessions = fixedTarget ? [] : allReady
  const [sessionChoice, setSessionChoice] = useState('')
  const chosenSessionId =
    inferenceSessionId ??
    (targetKind === 'session' ? sessionChoice || readySessions[0]?.id || '' : '')
  const sessionTarget = Boolean(chosenSessionId)

  const { data: suites, isLoading: suitesLoading } = useSuites(projectId ?? undefined)
  const { data: registry } = useRegistry(
    fixedTarget ? {} : { project_id: projectId ?? undefined, include_mock: false, limit: 200 },
  )
  const { data: models } = useModels({ project_id: projectId ?? undefined, limit: 200 })

  const versions = useMemo(
    () => (registry?.items ?? []).filter((version) => version.status !== 'archived'),
    [registry],
  )
  const [versionChoice, setVersionChoice] = useState('')
  const selectedVersionId = fixedVersionId ?? (versionChoice || versions[0]?.id || '')
  const selectedVersion = versions.find((version) => version.id === selectedVersionId)

  // Task type: if not given, read from the version's model (with a fixed target, from the
  // record in the version page's cache).
  const { data: fixedVersion } = useModelVersion(fixedVersionId ?? undefined)
  const modelId = fixedVersion?.fine_tuned_model_id ?? selectedVersion?.fine_tuned_model_id
  const taskType = sessionTarget
    ? 'llm-sft'
    : (fixedTaskType ?? models?.items.find((model) => model.id === modelId)?.task_type ?? null)

  // With a session target only sets of generation tasks are measured.
  const allSuites = useMemo(
    () => (suites ?? []).filter((suite) => !sessionTarget || SESSION_TASKS.has(suite.task_type)),
    [suites, sessionTarget],
  )
  const recommended =
    allSuites.find((suite) => suite.id === preferredSuiteId) ?? recommendSuite(allSuites, taskType)
  const [suiteChoice, setSuiteChoice] = useState('')
  const suite = allSuites.find((item) => item.id === (suiteChoice || recommended?.id))

  const [baselineChoice, setBaselineChoice] = useState<Baseline | null>(null)
  const classBaselines = supportsClassBaselines(suite?.task_type)
  const baseline =
    baselineChoice && (classBaselines || !['majority', 'random'].includes(baselineChoice))
      ? baselineChoice
      : defaultBaseline(suite)

  const [error, setError] = useState<string | null>(null)

  const judge = suite?.metric_config_json?.judge as
    { enabled?: boolean; model_ref?: string; base_model_id?: string } | undefined
  // Judge session: ready sessions serving the set's judge model (except the measured session).
  const judgeSessions = judge?.enabled
    ? allReady.filter(
        (row) =>
          row.id !== chosenSessionId &&
          row.engine !== 'pooling' &&
          ((judge.base_model_id && row.base_model_id === judge.base_model_id) ||
            (judge.model_ref &&
              !row.model_version_id &&
              row.source_json?.base_model_ref === judge.model_ref)),
      )
    : []
  // '' = not chosen yet (first session if any), 'local' = load in the container.
  const [judgeChoice, setJudgeChoice] = useState('')
  const judgeSessionId =
    judgeChoice === 'local' ? null : judgeChoice || judgeSessions[0]?.id || null
  const mismatch = Boolean(suite && taskType && suite.task_type !== taskType)
  const target = sessionTarget
    ? { inference_session_id: chosenSessionId }
    : checkpointId
      ? { checkpoint_id: checkpointId }
      : targetKind === 'version' && selectedVersionId
        ? { model_version_id: selectedVersionId }
        : null
  const canSubmit = Boolean(suite && target) && !start.isPending

  async function submit() {
    if (!suite || !target) return
    setError(null)
    try {
      const run = await start.mutateAsync({
        suite_id: suite.id,
        baseline,
        ...target,
        ...(judgeSessionId ? { judge_session_id: judgeSessionId } : {}),
      })
      toast('ok', t('evaluations.started'))
      onClose()
      navigate(`/app/evaluations/${run.id}`)
    } catch (exception) {
      setError(exception instanceof ApiError ? exception.message : t('errors.unknown'))
    }
  }

  return (
    <Dialog
      open
      onClose={onClose}
      title={t('evaluations.run')}
      description={t('flows.evaluate.description')}
      footer={
        <>
          <Button variant="ghost" onClick={onClose}>
            {t('app.cancel')}
          </Button>
          <Button
            variant="primary"
            disabled={!canSubmit}
            loading={start.isPending}
            onClick={submit}
          >
            <PlayCircle className="h-3.5 w-3.5" />
            {t('evaluations.run')}
          </Button>
        </>
      }
    >
      <div className="space-y-4">
        {error && <Alert tone="danger">{error}</Alert>}

        {!fixedTarget && readySessions.length > 0 && (
          <Field label={t('flows.evaluate.target')}>
            <SegmentedControl
              aria-label={t('flows.evaluate.target')}
              size="sm"
              value={targetKind}
              onValueChange={(value) => {
                setTargetKind(value)
                setSuiteChoice('')
              }}
              options={[
                { value: 'version', label: t('flows.evaluate.targetKinds.version') },
                { value: 'session', label: t('flows.evaluate.targetKinds.session') },
              ]}
            />
          </Field>
        )}

        {fixedTarget ? (
          <div className="rounded-panel border border-line bg-surface-sunken px-3 py-2">
            <p className="label-caps">{t('flows.evaluate.target')}</p>
            <p className="mt-0.5 font-mono text-xs text-ink">{targetLabel ?? '—'}</p>
            {checkpointId && (
              <p className="mt-1 text-2xs text-ink-faint">{t('flows.evaluate.checkpointHint')}</p>
            )}
            {inferenceSessionId && (
              <p className="mt-1 text-2xs text-ink-faint">{t('flows.evaluate.sessionHint')}</p>
            )}
          </div>
        ) : targetKind === 'session' ? (
          <Field
            label={t('flows.evaluate.session')}
            required
            hint={t('flows.evaluate.sessionHint')}
          >
            <Select
              value={chosenSessionId}
              onChange={(event) => setSessionChoice(event.target.value)}
            >
              {readySessions.map((row) => (
                <option key={row.id} value={row.id}>
                  {`${row.name} · ${row.source_json?.label ?? row.served_model_name}`}
                </option>
              ))}
            </Select>
          </Field>
        ) : versions.length === 0 ? (
          <Alert tone="info" title={t('flows.evaluate.noVersions')}>
            {t('flows.evaluate.noVersionsHint')}{' '}
            <Link to="/app/runs" className="text-signal hover:underline" onClick={onClose}>
              {t('flows.evaluate.goToRuns')}
            </Link>
          </Alert>
        ) : (
          <Field label={t('flows.evaluate.version')} required>
            <Select
              value={selectedVersionId}
              onChange={(event) => setVersionChoice(event.target.value)}
            >
              {versions.map((version) => (
                <option key={version.id} value={version.id}>
                  {`${version.model_name ?? '—'} v${version.version_no} · ${t(
                    `models.statuses.${version.status}` as never,
                  )}`}
                </option>
              ))}
            </Select>
          </Field>
        )}

        {!suitesLoading && allSuites.length === 0 ? (
          <Alert tone="warn" title={t('flows.evaluate.noSuites')}>
            {t('flows.evaluate.noSuitesHint')}{' '}
            <Link
              to="/app/evaluations?newSuite=1"
              className="text-signal hover:underline"
              onClick={onClose}
            >
              {t('evaluations.createSuite')}
            </Link>
          </Alert>
        ) : (
          <Field
            label={t('flows.evaluate.suite')}
            required
            hint={suite?.is_gold ? t('evaluations.goldHint') : undefined}
          >
            <Select
              value={suite?.id ?? ''}
              onChange={(event) => {
                setSuiteChoice(event.target.value)
                setBaselineChoice(null)
              }}
            >
              {allSuites.map((item) => (
                <option key={item.id} value={item.id}>
                  {`${item.name} · ${item.task_type}${item.is_gold ? ` · ${t('evaluations.goldSet')}` : ''}${
                    item.id === recommended?.id ? ` · ${t('flows.evaluate.recommended')}` : ''
                  }`}
                </option>
              ))}
            </Select>
          </Field>
        )}

        {mismatch && suite && (
          <Alert tone="warn">
            {t('flows.evaluate.taskMismatch', { suite: suite.task_type, model: taskType })}
          </Alert>
        )}

        {suite && (
          <Field
            label={t('evaluations.baseline')}
            hint={
              classBaselines
                ? t('flows.evaluate.baselineHint')
                : t('flows.evaluate.baselineGenHint')
            }
          >
            <SegmentedControl
              aria-label={t('evaluations.baseline')}
              size="sm"
              value={baseline}
              onValueChange={setBaselineChoice}
              options={BASELINES.map((value) => ({
                value,
                label: t(`evaluations.baselines.${value}`),
                disabled: !classBaselines && (value === 'majority' || value === 'random'),
              }))}
            />
          </Field>
        )}

        {judge?.enabled && (
          <div className="flex flex-wrap items-center gap-2 text-2xs text-ink-muted">
            <Badge tone="info">{t('evaluations.judge')}</Badge>
            <span className="font-mono">{judge.model_ref ?? judge.base_model_id ?? '—'}</span>
            <span>{t('flows.evaluate.judgeFromSuite')}</span>
          </div>
        )}

        {judge?.enabled &&
          (judgeSessions.length > 0 ? (
            <Field
              label={t('flows.evaluate.judgeRuntime')}
              hint={
                judgeSessionId
                  ? t('flows.evaluate.judgeSessionHint')
                  : t('flows.evaluate.judgeLocalHint')
              }
            >
              <Select
                aria-label={t('flows.evaluate.judgeRuntime')}
                value={judgeSessionId ?? 'local'}
                onChange={(event) => setJudgeChoice(event.target.value)}
              >
                {judgeSessions.map((row) => (
                  <option key={row.id} value={row.id}>
                    {t('flows.evaluate.judgeSessionOption', {
                      name: row.name,
                      engine: row.engine,
                    })}
                  </option>
                ))}
                <option value="local">{t('flows.evaluate.judgeLocal')}</option>
              </Select>
            </Field>
          ) : (
            <p className="text-2xs text-ink-faint">{t('flows.evaluate.judgeNoSession')}</p>
          ))}
      </div>
    </Dialog>
  )
}
