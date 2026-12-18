import { screen, waitFor } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { Route, Routes } from 'react-router-dom'
import { beforeEach, describe, expect, it } from 'vitest'
import i18n from '@/i18n'
import { renderWithProviders } from '@/test/utils'
import { StartEvaluationDialog } from './StartEvaluationDialog'
import {
  PROJECT_ID,
  VERSION_ID,
  apiError,
  makeSuite,
  makeVersion,
  page,
  signInAsResearcher,
  stubApi,
} from './lifecycle.testing'

const t = (key: string, options?: Record<string, unknown>) => i18n.t(key, options)

const GOLD = makeSuite()
const OTHER = makeSuite({ id: 'suite-plain', name: 'Duz set', is_gold: false })
const LLM = makeSuite({
  id: 'suite-llm',
  name: 'SOC yanit',
  task_type: 'llm-sft',
  is_gold: false,
  metric_config_json: { judge: { enabled: true, model_ref: 'Qwen/Qwen2.5-0.5B' } },
})

function routes(extra: Record<string, unknown> = {}) {
  return stubApi({
    '/v1/evaluation-suites': [OTHER, LLM, GOLD],
    '/v1/models': page([
      {
        id: 'model-1',
        project_id: PROJECT_ID,
        name: 'log-siniflandirici',
        description: null,
        base_model_id: null,
        task_type: 'text-classification',
        modality: 'text',
        created_at: '2026-09-20T10:00:00Z',
      },
    ]),
    [`/v1/model-versions/${VERSION_ID}`]: makeVersion(),
    '/v1/model-versions': page([makeVersion()]),
    'POST /v1/evaluation-runs': { id: 'eval-42', status: 'queued' },
    ...extra,
  })
}

function mount(props: Partial<Parameters<typeof StartEvaluationDialog>[0]> = {}) {
  return renderWithProviders(
    <Routes>
      <Route
        path="/here"
        element={
          <StartEvaluationDialog open onClose={() => {}} projectId={PROJECT_ID} {...props} />
        }
      />
      <Route path="/app/evaluations/:id" element={<p>degerlendirme sayfasi</p>} />
    </Routes>,
    { route: '/here' },
  )
}

describe('Start evaluation dialog', () => {
  beforeEach(() => signInAsResearcher())

  it('sends the correct body to the correct endpoint with the suggested defaults and goes to the detail', async () => {
    const { calls } = routes()
    mount({ versionId: VERSION_ID, targetLabel: 'log-siniflandirici v2' })

    // Gold set matching the task type and, for classification, the majority baseline selected.
    const submit = await screen.findByRole('button', { name: t('evaluations.run') })
    await waitFor(() => expect(submit).toBeEnabled())
    expect(
      screen.getByRole('radio', { name: t('evaluations.baselines.majority') }),
    ).toHaveAttribute('aria-checked', 'true')
    await userEvent.click(submit)

    await waitFor(() => expect(screen.getByText('degerlendirme sayfasi')).toBeInTheDocument())
    const post = calls.find((call) => call.method === 'POST')
    expect(post?.path).toBe('/v1/evaluation-runs')
    expect(post?.body).toEqual({
      suite_id: 'suite-gold',
      baseline: 'majority',
      model_version_id: VERSION_ID,
    })
  })

  it('a checkpoint target goes with checkpoint_id, no version id is sent', async () => {
    const { calls } = routes()
    mount({
      checkpointId: 'ckpt-100',
      targetLabel: 'kosu · step-100',
      taskType: 'text-classification',
    })
    expect(await screen.findByText('kosu · step-100')).toBeInTheDocument()
    expect(screen.getByText(t('flows.evaluate.checkpointHint'))).toBeInTheDocument()
    const submit = screen.getByRole('button', { name: t('evaluations.run') })
    await waitFor(() => expect(submit).toBeEnabled())
    await userEvent.click(submit)
    await waitFor(() => expect(calls.some((call) => call.method === 'POST')).toBe(true))
    const body = calls.find((call) => call.method === 'POST')?.body as Record<string, unknown>
    expect(body.checkpoint_id).toBe('ckpt-100')
    expect(body).not.toHaveProperty('model_version_id')
  })

  it('on a generative task the majority baseline is off and the previous version selected; the judge is read from the suite', async () => {
    routes()
    mount({ checkpointId: 'ckpt-100', targetLabel: 'sft · step-10', taskType: 'llm-sft' })
    const previous = await screen.findByRole('radio', {
      name: t('evaluations.baselines.previous_version'),
    })
    await waitFor(() => expect(previous).toHaveAttribute('aria-checked', 'true'))
    expect(screen.getByRole('radio', { name: t('evaluations.baselines.majority') })).toBeDisabled()
    expect(screen.getByText('Qwen/Qwen2.5-0.5B')).toBeInTheDocument()
  })

  it('opening without context selects a version; without a suite the way to create one is shown', async () => {
    routes({ '/v1/evaluation-suites': [] })
    mount()
    expect(await screen.findByText(t('flows.evaluate.noSuites'))).toBeInTheDocument()
    expect(screen.getByRole('link', { name: t('evaluations.createSuite') })).toHaveAttribute(
      'href',
      '/app/evaluations?newSuite=1',
    )
    expect(screen.getByRole('button', { name: t('evaluations.run') })).toBeDisabled()
  })

  it('if the server rejects, the dialog states the reason', async () => {
    routes({
      'POST /v1/evaluation-runs': apiError(
        409,
        'version_without_checkpoint',
        'Bu model versiyonuna bagli bir checkpoint yok.',
      ),
    })
    mount({ versionId: VERSION_ID, targetLabel: 'log-siniflandirici v2' })
    const submit = await screen.findByRole('button', { name: t('evaluations.run') })
    await waitFor(() => expect(submit).toBeEnabled())
    await userEvent.click(submit)
    // The reason is given in the UI language (translation of the server code, `lib/api.ts`).
    expect(await screen.findByText(t('errors.version_without_checkpoint'))).toBeInTheDocument()
  })
  it('version, suite and baseline are chosen by hand; a task mismatch gets a warning', async () => {
    const { calls } = routes({
      '/v1/model-versions': page([
        makeVersion(),
        makeVersion({ id: 'ver-old', version_no: 1, status: 'validated' }),
      ]),
    })
    mount()
    const pick = async (label: string, option: RegExp) => {
      await userEvent.click(await screen.findByRole('button', { name: new RegExp(`^${label}`) }))
      await userEvent.click(await screen.findByRole('option', { name: option }))
    }
    await pick(t('flows.evaluate.version'), /v1/)
    // Classification model: the gold classification set is suggested.
    const suiteButton = screen.getByRole('button', {
      name: new RegExp(`^${t('flows.evaluate.suite')}`),
    })
    await waitFor(() => expect(suiteButton).toHaveTextContent('SOC gold'))

    const mismatch = t('flows.evaluate.taskMismatch', {
      suite: 'llm-sft',
      model: 'text-classification',
    })
    await pick(t('flows.evaluate.suite'), /^SOC yanit/)
    expect(screen.getByText(mismatch)).toBeInTheDocument()

    await pick(t('flows.evaluate.suite'), /^Duz set/)
    expect(screen.queryByText(mismatch)).toBeNull()
    await userEvent.click(screen.getByRole('radio', { name: t('evaluations.baselines.random') }))
    await userEvent.click(screen.getByRole('button', { name: t('evaluations.run') }))
    await waitFor(() => expect(screen.getByText('degerlendirme sayfasi')).toBeInTheDocument())
    expect(calls.find((call) => call.method === 'POST')?.body).toEqual({
      suite_id: 'suite-plain',
      baseline: 'random',
      model_version_id: 'ver-old',
    })
  })

  it("for a session target the measured session and the judge's place are chosen", async () => {
    const ready = (id: string, name: string, ref: string) => ({
      id,
      name,
      status: 'ready',
      engine: 'vllm',
      served_model_name: name,
      model_version_id: null,
      source_json: { kind: 'base_model', label: `${name} model`, base_model_ref: ref },
    })
    const { calls } = routes({
      '/v1/inference/sessions': page([
        ready('sess-a', 'birinci', 'nvidia/x'),
        ready('sess-b', 'ikinci', 'nvidia/y'),
        ready('sess-j', 'yargic', 'Qwen/Qwen2.5-0.5B'),
      ]),
    })
    mount()
    await userEvent.click(
      await screen.findByRole('radio', { name: t('flows.evaluate.targetKinds.session') }),
    )
    await userEvent.click(
      screen.getByRole('button', { name: new RegExp(`^${t('flows.evaluate.session')}`) }),
    )
    await userEvent.click(await screen.findByRole('option', { name: 'ikinci · ikinci model' }))

    // The judge runs in its own session by default; loading it in the container can be chosen.
    const judgeRuntime = screen.getByRole('button', { name: t('flows.evaluate.judgeRuntime') })
    expect(judgeRuntime).toHaveTextContent(
      t('flows.evaluate.judgeSessionOption', { name: 'yargic', engine: 'vllm' }),
    )
    await userEvent.click(judgeRuntime)
    await userEvent.click(
      await screen.findByRole('option', { name: t('flows.evaluate.judgeLocal') }),
    )
    expect(screen.getByText(t('flows.evaluate.judgeLocalHint'))).toBeInTheDocument()

    await userEvent.click(screen.getByRole('button', { name: t('evaluations.run') }))
    await waitFor(() =>
      expect(calls.some((c) => c.method === 'POST' && c.path === '/v1/evaluation-runs')).toBe(true),
    )
    const body = calls.find((c) => c.method === 'POST' && c.path === '/v1/evaluation-runs')?.body
    expect(body).toEqual({
      suite_id: 'suite-llm',
      baseline: 'previous_version',
      inference_session_id: 'sess-b',
    })
  })

  it('session target: only generation suites, only the session id in the body', async () => {
    const { calls } = routes({
      '/v1/inference/sessions': page([
        {
          id: 'sess-1',
          name: 'qwen nvfp4',
          status: 'ready',
          served_model_name: 'qwen',
          source_json: { kind: 'base_model', label: 'Qwen3.6 NVFP4' },
        },
        { id: 'sess-2', name: 'kapali', status: 'stopped', source_json: { label: 'x' } },
      ]),
    })
    mount()
    await userEvent.click(
      await screen.findByRole('radio', { name: t('flows.evaluate.targetKinds.session') }),
    )
    expect(screen.getByText(t('flows.evaluate.sessionHint'))).toBeInTheDocument()
    // Classification sets are not listed; the generation set is suggested.
    const suiteButton = screen.getByRole('button', { name: new RegExp(t('flows.evaluate.suite')) })
    expect(suiteButton).toHaveTextContent('SOC yanit')
    const submit = screen.getByRole('button', { name: t('evaluations.run') })
    await waitFor(() => expect(submit).toBeEnabled())
    await userEvent.click(submit)
    await waitFor(() =>
      expect(calls.some((c) => c.method === 'POST' && c.path === '/v1/evaluation-runs')).toBe(true),
    )
    const body = calls.find((c) => c.method === 'POST' && c.path === '/v1/evaluation-runs')
      ?.body as Record<string, unknown>
    expect(body).toMatchObject({ suite_id: 'suite-llm', inference_session_id: 'sess-1' })
    expect(body.model_version_id).toBeUndefined()
    expect(body.checkpoint_id).toBeUndefined()
  })

  it("judge session: the session serving the suite's judge model is preselected and sent", async () => {
    const { calls } = routes({
      '/v1/inference/sessions': page([
        {
          id: 'sess-1',
          name: 'olculen',
          status: 'ready',
          engine: 'vllm',
          served_model_name: 'qwen',
          model_version_id: null,
          source_json: { kind: 'base_model', label: 'Qwen3.6 NVFP4', base_model_ref: 'nvidia/x' },
        },
        {
          id: 'sess-j',
          name: 'yargic',
          status: 'ready',
          engine: 'vllm',
          served_model_name: 'qwen-yargic',
          model_version_id: null,
          source_json: {
            kind: 'base_model',
            label: 'Qwen2.5 0.5B',
            base_model_ref: 'Qwen/Qwen2.5-0.5B',
          },
        },
      ]),
    })
    mount()
    await userEvent.click(
      await screen.findByRole('radio', { name: t('flows.evaluate.targetKinds.session') }),
    )
    // Measured session not in the judge list; judge session selected, the hint describes it.
    expect(await screen.findByText(t('flows.evaluate.judgeSessionHint'))).toBeInTheDocument()
    const submit = screen.getByRole('button', { name: t('evaluations.run') })
    await waitFor(() => expect(submit).toBeEnabled())
    await userEvent.click(submit)
    await waitFor(() =>
      expect(calls.some((c) => c.method === 'POST' && c.path === '/v1/evaluation-runs')).toBe(true),
    )
    const body = calls.find((c) => c.method === 'POST' && c.path === '/v1/evaluation-runs')
      ?.body as Record<string, unknown>
    expect(body).toMatchObject({
      suite_id: 'suite-llm',
      inference_session_id: 'sess-1',
      judge_session_id: 'sess-j',
    })
  })
})
