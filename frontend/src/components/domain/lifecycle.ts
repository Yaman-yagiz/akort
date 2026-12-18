/**
 * Pure helpers for the model lifecycle flows.
 *
 * The decision logic of the components in the run -> version -> evaluation ->
 * promotion chain (stage rail, failure card, dialogs, readiness list) lives
 * here; the components only draw. This way the rules are tested without
 * rendering.
 */
import type { TFunction } from 'i18next'
import type { ChartSeries } from '@/components/charts/MetricChart'
import type { EvaluationRunSummary } from '@/hooks/queries'
import { formatDecimal, formatRelative } from '@/lib/format'
import {
  isSystemMetric,
  metricGroup,
  metricLabel,
  stripPrefix,
  type MetricGroup,
} from '@/lib/metrics'
import { gateReasonText } from '@/lib/serverText'
import type {
  Checkpoint,
  EvaluationSuite,
  JobStatus,
  LogLine,
  ModelVersionDetail,
  PromoteGateResult,
} from '@/lib/types'

/* ------------------------------- Stage rail -------------------------------- */

/**
 * The values come from the backend's `TrainingStage` enum
 * (`backend/app/models/enums.py`). Two sibling values are not separate steps
 * on the rail: `preparing` (some templates emit it before loading the model)
 * folds into the model loading step, `preprocessing` into the tokenize step.
 */
export const RAIL_STAGES = [
  'queued',
  'loading_model',
  'tokenizing',
  'training',
  'evaluating',
  'saving',
  'done',
] as const

export type RailStage = (typeof RAIL_STAGES)[number]

const STAGE_ALIASES: Record<string, RailStage> = {
  preparing: 'loading_model',
  preprocessing: 'tokenizing',
  // With multiple slots, a job waiting for room in the memory ledger has not loaded the model yet.
  waiting_for_memory: 'queued',
}

export type StepState = 'complete' | 'active' | 'failed' | 'stopped' | 'pending'

export function normalizeStage(stage: string | null | undefined): RailStage | null {
  if (!stage) return null
  if ((RAIL_STAGES as readonly string[]).includes(stage)) return stage as RailStage
  return STAGE_ALIASES[stage] ?? null
}

/** State of each step: passed / active / failed / stopped / waiting. */
export function stageStates(stage: string | null | undefined, status: JobStatus): StepState[] {
  if (status === 'completed') return RAIL_STAGES.map(() => 'complete')

  let current = normalizeStage(stage)
  // The job left the queue but the container has not emitted a stage yet: preparing.
  if (
    status === 'preparing' &&
    (current === null || (current === 'queued' && stage !== 'waiting_for_memory'))
  ) {
    current = 'loading_model'
  }
  if (status === 'queued') current = 'queued'
  // If the stage is unknown, infer from the status: if running, it is training.
  if (current === null) current = status === 'running' ? 'training' : 'queued'

  const index = RAIL_STAGES.indexOf(current)
  const here: StepState =
    status === 'failed'
      ? 'failed'
      : status === 'cancelled' || status === 'orphaned'
        ? 'stopped'
        : 'active'
  return RAIL_STAGES.map((_, position) =>
    position < index ? 'complete' : position === index ? here : 'pending',
  )
}

/* -------------------------------- Failed run -------------------------------- */

/** Error codes that have a guide; the others fall back to the generic text. */
export const GUIDED_ERROR_CODES = [
  'oom',
  'host_oom',
  'data_error',
  'non_finite_loss',
  'post_processing',
  'runtime',
  'orphaned',
  'infrastructure',
  'validation',
  'disk_full',
] as const

/**
 * Error codes of failed runs that can resume from a checkpoint. For these the
 * server message says "You can resume from the last checkpoint" (timeout,
 * executor error, disk filled during the run); the button used to exist only
 * on `orphaned` and `cancelled` jobs.
 */
const RESUMABLE_FAILURES = new Set(['infrastructure', 'disk_full'])

export function canResume(status: string, errorCode: string | null): boolean {
  if (status === 'orphaned' || status === 'cancelled') return true
  return status === 'failed' && errorCode !== null && RESUMABLE_FAILURES.has(errorCode)
}

export function errorGuideKey(errorCode: string | null, status: string): string {
  const code = errorCode ?? (status === 'orphaned' ? 'orphaned' : null)
  return code && (GUIDED_ERROR_CODES as readonly string[]).includes(code) ? code : 'unknown'
}

// Carriage return and cursor movement (a progress bar redraws a line);
// the text after them is the real line. Colour codes are just removed.
// eslint-disable-next-line no-control-regex
const LINE_BREAKS = /\r|\u001b\[[0-9;]*[A-HJK]/
// eslint-disable-next-line no-control-regex
const ANSI = /\u001b\[[0-9;?]*[A-Za-z]/g

/**
 * Makes a log line readable. The tqdm progress bar and the real message
 * can land in the same record (`\r100%|###| 4/4\u001b[A[ERROR] ...`); the last
 * non-empty piece is taken, ANSI codes are dropped.
 */
export function cleanLogMessage(message: string): string {
  const parts = message.split(LINE_BREAKS).map((part) => part.replace(ANSI, '').trim())
  return parts.filter(Boolean).pop() ?? ''
}

/**
 * Error quote: the last of the error lines. Without error lines (if the
 * runner did not write the level), the last lines of the log tail. Empty
 * lines are dropped.
 */
export function errorExcerpt(errorLines: LogLine[], tail: LogLine[], max = 8): LogLine[] {
  const clean = (lines: LogLine[]) =>
    lines
      .map((line) => ({ ...line, message: cleanLogMessage(line.message) }))
      .filter((line) => line.message.length > 0)
  const errors = clean(errorLines)
  if (errors.length > 0) return errors.slice(-max)
  return clean(tail).slice(-max)
}

/* -------------------------------- Evaluation -------------------------------- */

export type Baseline = 'majority' | 'random' | 'previous_version' | 'none'

export const BASELINES: Baseline[] = ['majority', 'random', 'previous_version', 'none']

/** Majority/random baselines are computed only for classification (server rule). */
export function supportsClassBaselines(taskType: string | null | undefined): boolean {
  return !taskType || taskType === 'text-classification'
}

/**
 * Suggested set: the gold set matching the model's task type, else the first matching set.
 * If no set matches, the gold set (or the first set) is selected and the mismatch is stated.
 */
export function recommendSuite(
  suites: EvaluationSuite[],
  taskType: string | null | undefined,
): EvaluationSuite | undefined {
  const matching = taskType ? suites.filter((suite) => suite.task_type === taskType) : suites
  return (
    matching.find((suite) => suite.is_gold) ??
    matching[0] ??
    suites.find((suite) => suite.is_gold) ??
    suites[0]
  )
}

/** Domain-aware default: majority class for classification, previous version otherwise. */
export function defaultBaseline(suite: EvaluationSuite | undefined): Baseline {
  if (!suite) return 'majority'
  if (!supportsClassBaselines(suite.task_type)) return 'previous_version'
  const configured = suite.metric_config_json?.baseline
  return BASELINES.includes(configured as Baseline) ? (configured as Baseline) : 'majority'
}

/* ------------------------------ Checkpoint --------------------------------- */

/** Non-deleted checkpoints; the best first, then by step from newest to oldest. */
export function orderCheckpoints(checkpoints: Checkpoint[]): Checkpoint[] {
  return checkpoints
    .filter((checkpoint) => !checkpoint.deleted_at)
    .sort((a, b) => Number(b.is_best) - Number(a.is_best) || b.step - a.step)
}

/** Early stopping patience from the config; 0 if disabled. */
export function earlyStoppingPatience(config: Record<string, unknown> | undefined): number {
  const value = Number(config?.early_stopping_patience ?? 0)
  return Number.isFinite(value) && value > 0 ? value : 0
}

/**
 * Did the completed run finish before the planned step (early stopping)?
 * It used to show "4 / 30" without saying why.
 */
export function stoppedEarly(
  status: string | undefined,
  patience: number,
  currentStep: number,
  totalSteps: number | null,
): boolean {
  return status === 'completed' && patience > 0 && !!totalSteps && currentStep < totalSteps
}

/**
 * Whether the value in the summary comes from the SAVED model (best checkpoint
 * restored) and from which step. With early stopping on, the best checkpoint is
 * loaded at the end of training; the summary is its measurement, while the last
 * point of the chart is the last step's. Stated only if the best checkpoint's own
 * measurement is the SAME as the summary.
 */
export function savedModelStep(
  primary: { key: string; value: number } | null,
  checkpoints: Checkpoint[],
  lastStep: number,
  patience: number,
): number | null {
  if (!primary || patience <= 0) return null
  const best = checkpoints.find((checkpoint) => checkpoint.is_best && !checkpoint.deleted_at)
  if (!best || best.step === lastStep || best.metric_value == null) return null
  const key = (best.metric_key ?? '').replace(/^eval_/, 'eval/')
  if (key !== primary.key) return null
  const tolerance = 1e-4 * Math.max(1, Math.abs(primary.value))
  return Math.abs(best.metric_value - primary.value) <= tolerance ? best.step : null
}

/* --------------------------------- Metrics --------------------------------- */

export const GROUP_ORDER: MetricGroup[] = ['evaluation', 'training', 'system']

export interface RunSeriesSplit {
  primary: ChartSeries | null
  /** Quality loss series (train/loss, eval/loss); excluding the primary. */
  loss: ChartSeries[]
  groups: Record<MetricGroup, ChartSeries[]>
}

export function isLossKey(key: string): boolean {
  return stripPrefix(key)
    .split(/[/_@.-]+/)
    .includes('loss')
}

/**
 * Splits the run's series into panels (R8a).
 *
 * EVERYTHING except loss and learning rate used to be drawn on one axis:
 * with `total_flos` (1e12) next to `f1` (0..1) the quality lines looked
 * flat. The primary metric (chosen on the server) is set apart; system
 * numbers (runtime, *_per_second, flos, epoch, lr) go to their own group.
 */
export function splitRunSeries(
  series: ChartSeries[],
  primaryKey: string | null | undefined,
): RunSeriesSplit {
  const split: RunSeriesSplit = {
    primary: null,
    loss: [],
    groups: { evaluation: [], training: [], system: [] },
  }
  for (const item of series) {
    if (primaryKey && item.key === primaryKey) {
      split.primary = item
    } else if (isSystemMetric(item.key)) {
      split.groups.system.push(item)
    } else if (isLossKey(item.key)) {
      split.loss.push(item)
    } else {
      split.groups[metricGroup(item.key)].push(item)
    }
  }
  return split
}

/**
 * If `eval_loss` and `eval/loss` carry the SAME value, one row stays.
 * If the values differ both stay: `train_loss` (summary) and `train/loss`
 * (last step) are not the same thing and dropping one loses information.
 */
export function dedupeMetrics(metrics: Record<string, number>): Array<[string, number]> {
  const seen = new Map<string, number>()
  const out: Array<[string, number]> = []
  for (const [key, value] of Object.entries(metrics)) {
    if (typeof value !== 'number' || Number.isNaN(value)) continue
    const canonical = key.toLowerCase().replace(/^(eval|train|test)_/, '$1/')
    const previous = seen.get(canonical)
    if (previous !== undefined && Math.abs(previous - value) < 1e-12) continue
    seen.set(canonical, value)
    out.push([key, value])
  }
  return out
}

/* -------------------------- Release readiness (R12) -------------------------- */

/**
 * ok: done · todo: must be done · warn: can pass with a reason ·
 * blocked: blocker · info: information (not counted) · loading: not known yet.
 */
export type ReadinessState = 'ok' | 'todo' | 'warn' | 'blocked' | 'info' | 'loading'

export interface ReadinessItem {
  key: string
  state: ReadinessState
  label: string
  detail?: string
  /** Default: required. Optional items do not count. */
  optional?: boolean
  action?: { label: string; onClick?: () => void; to?: string }
}

/** Counter: how many of the required items are done. */
export function readinessScore(items: ReadinessItem[]): { passed: number; total: number } {
  const counted = items.filter((item) => !item.optional && item.state !== 'info')
  return {
    passed: counted.filter((item) => item.state === 'ok').length,
    total: counted.length,
  }
}

export type VersionAction = 'evaluate' | 'validate' | 'promote' | 'export'

/**
 * Permissions for version actions (RBAC, in the version's project). `promote`: with the
 * rule off, `model:promote`; with the two-person rule on, opening a request (`model:write`).
 */
export type VersionPermissions = Record<VersionAction, boolean>

/** No action permission at all (viewer, DEMO version). */
export const NO_VERSION_PERMISSIONS: VersionPermissions = {
  evaluate: false,
  validate: false,
  promote: false,
  export: false,
}

/**
 * The page's SINGLE primary action, by version state (R12):
 * not evaluated -> Evaluate; evaluated draft -> Validate;
 * validated -> Promote; released -> Export. There used to be three equal buttons
 * and on a draft "Promote et" got stuck in the server's state machine
 * (no draft -> promoted transition).
 */
export function primaryActionFor(
  version: Pick<ModelVersionDetail, 'status' | 'is_mock'>,
  evaluated: boolean,
  can: VersionPermissions,
): VersionAction | null {
  if (version.is_mock || version.status === 'archived') return null
  const action: VersionAction =
    version.status === 'promoted'
      ? 'export'
      : !evaluated
        ? 'evaluate'
        : version.status === 'draft'
          ? 'validate'
          : 'promote'
  // No primary action for someone without permission (the server would reject it anyway).
  return can[action] ? action : null
}

/** Readiness list items: evaluation, gate, file, state, license. */
export function readinessItems({
  t,
  version,
  gate,
  gateLoading,
  goldSuiteId,
  evaluations,
  suiteName,
  twoPerson,
  can,
  onEvaluate,
  onValidate,
  onDossier,
  onExport,
}: {
  t: TFunction
  version: ModelVersionDetail
  gate: PromoteGateResult | undefined
  gateLoading: boolean
  goldSuiteId: string | null
  evaluations: EvaluationRunSummary[]
  suiteName: (id: string) => string
  twoPerson: boolean
  can: VersionPermissions
  onEvaluate: () => void
  onValidate: () => void
  onDossier: () => void
  onExport: () => void
}): ReadinessItem[] {
  const items: ReadinessItem[] = []
  const completed = evaluations.filter((item) => item.status === 'completed')
  const gold = goldSuiteId ? completed.find((item) => item.suite_id === goldSuiteId) : undefined
  const pending = evaluations.find((item) => item.status === 'queued' || item.status === 'running')

  // 1) Gold set evaluation
  if (gold) {
    const headline = gold.headline_metric
      ? `${metricLabel(gold.headline_metric.key)} ${formatDecimal(gold.headline_metric.value, 4)} · `
      : ''
    items.push({
      key: 'evaluation',
      state: 'ok',
      label: t('flows.readiness.goldEvaluated'),
      detail: `${suiteName(gold.suite_id)} · ${headline}${formatRelative(
        gold.finished_at ?? gold.created_at,
      )}`,
    })
  } else if (pending) {
    items.push({
      key: 'evaluation',
      state: 'loading',
      label: t('flows.readiness.evaluationRunning'),
      detail: suiteName(pending.suite_id),
      action: { label: t('flows.readiness.open'), to: `/app/evaluations/${pending.id}` },
    })
  } else if (!gateLoading && !goldSuiteId) {
    items.push({
      key: 'evaluation',
      state: 'warn',
      label: t('flows.readiness.noGold'),
      detail: t('flows.readiness.noGoldHint'),
      action: can.evaluate
        ? { label: t('evaluations.createSuite'), to: '/app/evaluations?newSuite=1' }
        : undefined,
    })
  } else {
    items.push({
      key: 'evaluation',
      state: gateLoading ? 'loading' : 'todo',
      label: t('flows.readiness.goldMissing'),
      detail:
        completed.length > 0
          ? t('flows.readiness.otherEvaluations', { count: completed.length })
          : undefined,
      action:
        can.evaluate && !version.is_mock
          ? { label: t('flows.nextSteps.evaluate'), onClick: onEvaluate }
          : undefined,
    })
  }

  // 2) Promotion gate (gold set + evidence together). A released version has already
  // passed the gate; the gate would compare it with itself, which is meaningless.
  if (version.status !== 'promoted') {
    items.push({
      key: 'gate',
      state: !gate ? 'loading' : gate.allowed ? 'ok' : gate.requires_override ? 'warn' : 'blocked',
      label: !gate
        ? t('models.promoteGate')
        : gate.allowed
          ? t('flows.readiness.gateOpen')
          : gate.requires_override
            ? t('flows.readiness.gateOverride')
            : t('flows.readiness.gateBlocked'),
      detail: gate ? gateReasonText(gate) : undefined,
    })
  }

  // 3) Compliance file (the gate's evidence section)
  const dossier = gate?.dossier
  if (dossier && typeof dossier.complete === 'boolean') {
    items.push({
      key: 'dossier',
      state: dossier.complete ? 'ok' : 'todo',
      label: dossier.complete
        ? t('flows.readiness.dossierComplete')
        : t('flows.readiness.dossierMissing', { count: dossier.missing_items?.length ?? 0 }),
      detail: dossier.complete ? undefined : (dossier.missing_items ?? []).join(', '),
      action: dossier.complete ? undefined : { label: t('dossier.tab'), onClick: onDossier },
    })
  } else if (!version.is_mock) {
    items.push({
      key: 'dossier',
      state: gate ? 'info' : 'loading',
      label: t('dossier.tab'),
      detail: gate ? t('runDetail.notMeasured') : undefined,
    })
  }

  // 4) State: promotion only from a validated version (server state machine).
  items.push({
    key: 'status',
    state:
      version.status === 'validated' || version.status === 'promoted'
        ? 'ok'
        : version.status === 'archived'
          ? 'blocked'
          : 'todo',
    label:
      version.status === 'draft'
        ? t('flows.readiness.draft')
        : t('flows.readiness.status', {
            status: t(`models.statuses.${version.status}` as never),
          }),
    detail: version.status === 'draft' ? t('flows.version.draftHint') : undefined,
    action:
      version.status === 'draft' && can.validate
        ? { label: t('flows.version.validate'), onClick: onValidate }
        : undefined,
  })

  // 5) License
  items.push({
    key: 'license',
    state: version.base_model_license ? 'ok' : 'warn',
    label: version.base_model_license
      ? t('flows.readiness.license', { license: version.base_model_license })
      : t('models.licenseMissing'),
  })

  // 6) Export (optional)
  items.push({
    key: 'exports',
    optional: true,
    state: version.export_count > 0 ? 'ok' : 'todo',
    label:
      version.export_count > 0
        ? t('flows.readiness.exports', { count: version.export_count })
        : t('flows.readiness.noExports'),
    action:
      version.export_count === 0 && can.export
        ? { label: t('exports.create'), onClick: onExport }
        : undefined,
  })

  // 7) Two-person rule (info)
  if (twoPerson) {
    items.push({
      key: 'approval',
      state: 'info',
      label: t('enterprise.approvals.ruleTitle'),
      detail: t('flows.readiness.twoPerson'),
    })
  }
  return items
}
