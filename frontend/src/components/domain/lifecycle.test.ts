import { describe, expect, it } from 'vitest'
import i18n from '@/i18n'
import {
  NO_VERSION_PERMISSIONS,
  RAIL_STAGES,
  cleanLogMessage,
  dedupeMetrics,
  defaultBaseline,
  earlyStoppingPatience,
  errorExcerpt,
  errorGuideKey,
  orderCheckpoints,
  primaryActionFor,
  readinessItems,
  readinessScore,
  recommendSuite,
  savedModelStep,
  splitRunSeries,
  stageStates,
  stoppedEarly,
} from './lifecycle'
import { CHECKPOINTS, makeGate, makeSuite, makeVersion } from './lifecycle.testing'
import type { LogLine } from '@/lib/types'

describe('stage rail', () => {
  it('follows the backend TrainingStage order (preprocessing folds into the tokenize step)', () => {
    // backend/app/models/enums.py: queued, loading_model, tokenizing,
    // preprocessing, training, evaluating, saving, done
    expect(RAIL_STAGES).toEqual([
      'queued',
      'loading_model',
      'tokenizing',
      'training',
      'evaluating',
      'saving',
      'done',
    ])
  })

  it('in a running run the passed steps are done and there is a single active step', () => {
    expect(stageStates('training', 'running')).toEqual([
      'complete',
      'complete',
      'complete',
      'active',
      'pending',
      'pending',
      'pending',
    ])
  })

  it('model loading is active in the preparing state; preparing/preprocessing aliases', () => {
    expect(stageStates('queued', 'preparing').indexOf('active')).toBe(1)
    expect(stageStates('preparing', 'preparing').indexOf('active')).toBe(1)
    expect(stageStates('preprocessing', 'running').indexOf('active')).toBe(2)
  })

  it('a job waiting for memory does not appear to have moved to model loading', () => {
    // With multiple slots, a job in `preparing` waits for room in the memory ledger.
    expect(stageStates('waiting_for_memory', 'preparing').indexOf('active')).toBe(0)
  })

  it('a failed run is marked at the step where it failed; all done for a completed run', () => {
    const failed = stageStates('training', 'failed')
    expect(failed[3]).toBe('failed')
    expect(failed.slice(4).every((state) => state === 'pending')).toBe(true)
    expect(stageStates('done', 'completed').every((state) => state === 'complete')).toBe(true)
    expect(stageStates('training', 'cancelled')[3]).toBe('stopped')
  })

  it('queued: only the first step is active', () => {
    expect(stageStates('queued', 'queued')).toEqual([
      'active',
      'pending',
      'pending',
      'pending',
      'pending',
      'pending',
      'pending',
    ])
  })
})

describe('failed run', () => {
  it('error code guide; an unknown code falls back to the general guide', () => {
    expect(errorGuideKey('oom', 'failed')).toBe('oom')
    expect(errorGuideKey(null, 'orphaned')).toBe('orphaned')
    expect(errorGuideKey('something_new', 'failed')).toBe('unknown')
    // The guide has text in both languages.
    for (const key of ['oom', 'data_error', 'post_processing', 'runtime', 'orphaned', 'unknown']) {
      expect(i18n.exists(`flows.failure.guide.${key}.cause`)).toBe(true)
      expect(i18n.exists(`flows.failure.guide.${key}.fix`)).toBe(true)
    }
  })

  it('cleans the log line: line prefixes and ANSI leftovers go', () => {
    expect(cleanLogMessage('\r100%|##| 4/4\u001b[A[ERROR] ERROR [runtime] KeyError')).toBe(
      '[ERROR] ERROR [runtime] KeyError',
    )
  })

  it('the last of the excerpt error lines; otherwise the end of the log tail', () => {
    const line = (seq: number, level: string, message: string): LogLine => ({
      ts: '2026-09-26T00:40:15Z',
      level,
      message,
      seq,
    })
    const errors = Array.from({ length: 12 }, (_, index) => line(index, 'ERROR', `hata ${index}`))
    const excerpt = errorExcerpt(errors, [], 8)
    expect(excerpt).toHaveLength(8)
    expect(excerpt.at(-1)?.message).toBe('hata 11')

    const tail = [line(1, 'INFO', 'a'), line(2, 'INFO', ''), line(3, 'INFO', 'b')]
    expect(errorExcerpt([], tail).map((item) => item.message)).toEqual(['a', 'b'])
  })
})

describe('evaluation defaults', () => {
  const gold = makeSuite()
  const plain = makeSuite({ id: 'suite-plain', name: 'Duz', is_gold: false })
  const llm = makeSuite({
    id: 'suite-llm',
    name: 'SOC yanit',
    task_type: 'llm-sft',
    is_gold: false,
  })

  it('the gold suite matching the task type is suggested', () => {
    expect(recommendSuite([plain, llm, gold], 'text-classification')?.id).toBe('suite-gold')
    expect(recommendSuite([plain, llm, gold], 'llm-sft')?.id).toBe('suite-llm')
    // If no set matches, the gold set; the mismatch is stated in the dialog.
    expect(recommendSuite([gold], 'llm-sft')?.id).toBe('suite-gold')
    expect(recommendSuite([], 'llm-sft')).toBeUndefined()
  })

  it('the baseline field is deliberate: majority for classification, previous version for generative', () => {
    expect(defaultBaseline(gold)).toBe('majority')
    expect(defaultBaseline(makeSuite({ metric_config_json: { baseline: 'random' } }))).toBe(
      'random',
    )
    expect(defaultBaseline(llm)).toBe('previous_version')
  })
})

describe('checkpoint order', () => {
  it('the best first, no deleted ones', () => {
    const ordered = orderCheckpoints([
      ...CHECKPOINTS,
      { ...CHECKPOINTS[0], id: 'silik', step: 200, deleted_at: '2026-09-25T11:00:00Z' },
    ])
    expect(ordered.map((item) => item.id)).toEqual(['ckpt-100', 'ckpt-150', 'ckpt-50'])
  })
})

describe('metric groups', () => {
  const series = (key: string, points = 3) => ({
    key,
    label: key,
    points: Array.from({ length: points }, (_, index) => ({ step: index, value: index })),
  })

  it('the primary is separated; system counts and lr in their own group; loss separate', () => {
    const split = splitRunSeries(
      [
        series('eval/f1_macro'),
        series('eval/accuracy'),
        series('eval/loss'),
        series('train/loss'),
        series('train/learning_rate'),
        series('train/total_flos'),
        series('eval/runtime'),
        series('eval/samples_per_second'),
        series('train/grad_norm'),
        series('train/epoch'),
      ],
      'eval/f1_macro',
    )
    expect(split.primary?.key).toBe('eval/f1_macro')
    expect(split.loss.map((item) => item.key)).toEqual(['eval/loss', 'train/loss'])
    expect(split.groups.evaluation.map((item) => item.key)).toEqual(['eval/accuracy'])
    expect(split.groups.system.map((item) => item.key).sort()).toEqual(
      [
        'eval/runtime',
        'eval/samples_per_second',
        'train/epoch',
        'train/grad_norm',
        'train/learning_rate',
        'train/total_flos',
      ].sort(),
    )
  })

  it('an eval_x / eval/x copy with the same value once; ones with different values stay', () => {
    const rows = dedupeMetrics({
      'eval/loss': 0.4,
      eval_loss: 0.4,
      'train/loss': 0.5,
      train_loss: 0.6,
    })
    expect(rows.map(([key]) => key)).toEqual(['eval/loss', 'train/loss', 'train_loss'])
  })
})

describe('version decision center', () => {
  it('a single primary action by state', () => {
    const draft = makeVersion()
    const all = { evaluate: true, validate: true, promote: true, export: true }
    expect(primaryActionFor(draft, false, all)).toBe('evaluate')
    expect(primaryActionFor(draft, true, all)).toBe('validate')
    expect(primaryActionFor({ ...draft, status: 'validated' }, true, all)).toBe('promote')
    expect(primaryActionFor({ ...draft, status: 'promoted' }, true, all)).toBe('export')
    expect(primaryActionFor({ ...draft, is_mock: true }, true, all)).toBeNull()
    expect(primaryActionFor(draft, true, NO_VERSION_PERMISSIONS)).toBeNull()
  })

  it("the primary action is offered only with that action's permission", () => {
    // Contributor: evaluates and validates, cannot promote directly (no `model:promote`).
    const contributor = { evaluate: true, validate: true, promote: false, export: true }
    const validated = makeVersion({ status: 'validated' })
    expect(primaryActionFor(validated, true, contributor)).toBeNull()
    expect(primaryActionFor(makeVersion(), true, contributor)).toBe('validate')
  })

  it('the readiness list carries the gate result, the dossier and the state', () => {
    const noop = () => undefined
    const items = readinessItems({
      t: i18n.t.bind(i18n),
      version: makeVersion(),
      gate: makeGate(),
      gateLoading: false,
      goldSuiteId: 'suite-gold',
      evaluations: [],
      suiteName: () => 'SOC gold',
      twoPerson: true,
      can: { evaluate: true, validate: true, promote: true, export: true },
      onEvaluate: noop,
      onValidate: noop,
      onDossier: noop,
      onExport: noop,
    })
    const byKey = Object.fromEntries(items.map((item) => [item.key, item]))
    expect(byKey.evaluation.state).toBe('todo')
    expect(byKey.evaluation.action?.label).toBe(i18n.t('flows.nextSteps.evaluate'))
    expect(byKey.gate.state).toBe('warn')
    expect(byKey.gate.detail).toContain('gold set')
    expect(byKey.dossier.state).toBe('todo')
    expect(byKey.status.state).toBe('todo')
    expect(byKey.license.state).toBe('ok')
    expect(byKey.exports.optional).toBe(true)
    expect(byKey.approval.state).toBe('info')
    // Optional and info items do not count.
    expect(readinessScore(items)).toEqual({ passed: 1, total: 5 })
  })
})

describe('early stopping and the saved model', () => {
  it('a completed run that ended before the plan was early stopped', () => {
    const patience = earlyStoppingPatience({ early_stopping_patience: 1 })
    expect(patience).toBe(1)
    expect(stoppedEarly('completed', patience, 4, 30)).toBe(true)
    expect(stoppedEarly('completed', patience, 30, 30)).toBe(false)
    expect(stoppedEarly('cancelled', patience, 4, 30)).toBe(false)
    expect(stoppedEarly('completed', earlyStoppingPatience({}), 4, 30)).toBe(false)
  })

  it("states the step when the summary is the best checkpoint's measurement", () => {
    const [ckpt50, ckpt100] = CHECKPOINTS
    const best = [{ ...ckpt50!, is_best: true, metric_key: 'eval_f1_macro', metric_value: 0.7 }]
    const primary = { key: 'eval/f1_macro', value: 0.7 }
    expect(savedModelStep(primary, best, 100, 2)).toBe(50)
    // With early stopping off, the model of the last step is saved.
    expect(savedModelStep(primary, best, 100, 0)).toBeNull()
    // If the value does not match, no source is claimed.
    expect(savedModelStep({ ...primary, value: 0.9 }, best, 100, 2)).toBeNull()
    // If the best checkpoint is the last step, there is nothing extra to say.
    expect(
      savedModelStep(primary, [{ ...ckpt100!, is_best: true, metric_value: 0.7 }], 100, 2),
    ).toBeNull()
  })
})
