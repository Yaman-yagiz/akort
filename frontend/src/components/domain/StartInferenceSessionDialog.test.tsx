import { fireEvent, screen, waitFor } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { Route, Routes } from 'react-router-dom'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import i18n from '@/i18n'
import { useToastStore } from '@/components/ui/feedback'
import { findRawKeys } from '@/test/rawKeys'
import { renderWithProviders } from '@/test/utils'
import { useAuthStore } from '@/store/auth'
import type { InferenceOptions, InferenceSessionConfig } from '@/lib/types'
import { PROJECT_ID, apiError, page, signInAsResearcher, stubApi } from './lifecycle.testing'
import { StartInferenceSessionDialog } from './StartInferenceSessionDialog'

const t = (key: string, options?: Record<string, unknown>) => i18n.t(key, options)

const CONFIG: InferenceSessionConfig = {
  max_model_len: 4096,
  gpu_memory_utilization: 0.4,
  max_num_seqs: 8,
  max_num_batched_tokens: null,
  dtype: 'auto',
  kv_cache_dtype: 'auto',
  enable_prefix_caching: true,
  enable_chunked_prefill: true,
  async_scheduling: false,
  enforce_eager: false,
  language_model_only: false,
  trust_remote_code: false,
  attention_backend: null,
  moe_backend: null,
  speculative_mtp_tokens: null,
  load_format: 'auto',
  reasoning_parser: null,
  tool_call_parser: null,
  enable_auto_tool_choice: false,
}

function options(overrides: Partial<InferenceOptions> = {}): InferenceOptions {
  return {
    supported: true,
    engine: 'transformers',
    reason: null,
    unified_memory: false,
    memory_fraction_cap: 0.9,
    resident_fraction: 0,
    default_ttl_minutes: 120,
    max_ttl_minutes: 1440,
    presets: [
      { key: 'default', engine: 'vllm', base_model_hf_id: null, config: CONFIG, source: null },
    ],
    servable_tasks: ['inference', 'llm-pretrain', 'llm-preference', 'llm-sft'],
    min_job_fraction: 0.15,
    ...overrides,
  }
}

function baseModel(id: string, name: string, tasks: string[], hf: string) {
  return {
    id,
    key: id,
    display_name: name,
    hf_id: hf,
    local_path: null,
    family: 'x',
    modality: 'text',
    task_types: tasks,
    param_count: 494_000_000,
    context_length: 32768,
    license: 'apache-2.0',
    requires_hf_token: false,
    supported_quantizations: [],
    is_verified_on_this_gpu: false,
    notes: null,
  }
}

const QWEN = baseModel(
  'bm-qwen',
  'Qwen2.5 0.5B Instruct',
  ['llm-sft'],
  'Qwen/Qwen2.5-0.5B-Instruct',
)
const BERT = baseModel('bm-bert', 'BERT base', ['text-classification'], 'bert-base')
const NVFP4 = baseModel(
  'bm-nvfp4',
  'Qwen3.6 35B NVFP4',
  ['inference'],
  'nvidia/Qwen3.6-35B-A3B-NVFP4',
)

const BGE = baseModel('bm-bge', 'BGE-M3', ['embedding'], 'BAAI/bge-m3')

function routes(opts: InferenceOptions, sessions: unknown[] = []) {
  return stubApi({
    '/v1/inference/options': opts,
    '/v1/inference/sessions': page(sessions),
    '/v1/base-models': page([QWEN, BERT, NVFP4, BGE]),
    '/v1/models': page([]),
    '/v1/model-versions': page([]),
    'POST /v1/inference/sessions': { id: 'sess-9', status: 'queued' },
  })
}

function mount() {
  return renderWithProviders(
    <Routes>
      <Route
        path="/here"
        element={<StartInferenceSessionDialog open onClose={() => {}} projectId={PROJECT_ID} />}
      />
      <Route path="/app/inference/:id" element={<p>oturum sayfasi</p>} />
    </Routes>,
    { route: '/here' },
  )
}

async function pickModel(name: RegExp) {
  await userEvent.click(
    await screen.findByRole('button', { name: new RegExp(t('inference.form.baseModel')) }),
  )
  await userEvent.click(await screen.findByRole('option', { name }))
}

describe('Open inference session dialog', () => {
  beforeEach(() => signInAsResearcher())
  afterEach(() => vi.unstubAllGlobals())

  it('Mac (transformers): only servable models, no memory share, correct body', async () => {
    const { calls } = routes(options())
    mount()
    await userEvent.type(
      await screen.findByRole('textbox', { name: new RegExp(t('inference.form.name')) }),
      'qwen deneme',
    )
    await userEvent.click(
      await screen.findByRole('button', { name: new RegExp(t('inference.form.baseModel')) }),
    )
    // The classification model is not in the list; only the vLLM model is marked.
    expect(screen.queryByRole('option', { name: /BERT/ })).toBeNull()
    expect(
      screen.getByRole('option', { name: new RegExp(t('inference.form.inferenceOnly')) }),
    ).toBeInTheDocument()
    await userEvent.click(screen.getByRole('option', { name: /Qwen2.5 0.5B/ }))

    expect(screen.getByText(t('inference.form.transformersNote'))).toBeInTheDocument()
    expect(screen.queryByRole('slider', { name: t('inference.form.memoryShare') })).toBeNull()
    expect(findRawKeys(document.body)).toEqual([])

    await userEvent.click(screen.getByRole('button', { name: t('inference.form.submit') }))
    expect(await screen.findByText('oturum sayfasi')).toBeInTheDocument()
    const call = calls.find((c) => c.method === 'POST' && c.path === '/v1/inference/sessions')
    expect(call?.body).toMatchObject({
      project_id: PROJECT_ID,
      name: 'qwen deneme',
      base_model_id: 'bm-qwen',
      preset: 'default',
      ttl_minutes: 120,
      config: { max_model_len: 4096 },
    })
  })

  it('choosing an embedding model says the engine settings do not apply', async () => {
    routes(
      options({
        servable_tasks: [
          'embedding',
          'inference',
          'llm-pretrain',
          'llm-preference',
          'llm-sft',
          'reranking',
        ],
      }),
    )
    mount()
    await pickModel(/BGE-M3/)
    expect(screen.getByText(t('inference.form.poolingNote'))).toBeInTheDocument()
    expect(screen.queryByText(t('inference.form.transformersNote'))).toBeNull()
    await pickModel(/Qwen2.5 0.5B/)
    expect(screen.queryByText(t('inference.form.poolingNote'))).toBeNull()
    expect(screen.getByText(t('inference.form.transformersNote'))).toBeInTheDocument()
  })

  it('"Prepare": the session is queued, the user stays where they are', async () => {
    const { calls } = routes(options())
    mount()
    await userEvent.type(
      await screen.findByRole('textbox', { name: new RegExp(t('inference.form.name')) }),
      'arka planda',
    )
    await pickModel(/Qwen2.5 0.5B/)
    await userEvent.click(screen.getByRole('button', { name: t('inference.form.prepare') }))
    await waitFor(() =>
      expect(calls.some((c) => c.method === 'POST' && c.path === '/v1/inference/sessions')).toBe(
        true,
      ),
    )
    expect(screen.queryByText('oturum sayfasi')).toBeNull()
  })

  it('warns when the same model is in an open session and links to that session', async () => {
    routes(options(), [
      {
        id: 'sess-1',
        name: 'mevcut qwen',
        base_model_id: 'bm-qwen',
        model_version_id: null,
        status: 'ready',
      },
      {
        id: 'sess-2',
        name: 'eski qwen',
        base_model_id: 'bm-qwen',
        model_version_id: null,
        status: 'stopped',
      },
    ])
    mount()
    await pickModel(/Qwen2.5 0.5B/)
    const alert = (await screen.findByText(t('inference.form.sameModel'))).closest(
      '[role="alert"]',
    ) as HTMLElement
    expect(alert).toHaveTextContent('mevcut qwen')
    expect(alert).not.toHaveTextContent('eski qwen')
    expect(screen.getByRole('link', { name: 'mevcut qwen' })).toHaveAttribute(
      'href',
      '/app/inference/sess-1',
    )
    // The warning is not a blocker: different settings (e.g. context length) may be needed.
    await userEvent.type(
      screen.getByRole('textbox', { name: new RegExp(t('inference.form.name')) }),
      'ikinci kopya',
    )
    expect(screen.getByRole('button', { name: t('inference.form.prepare') })).toBeEnabled()
  })

  it('a model served only by vLLM cannot start on a Mac install', async () => {
    routes(options())
    mount()
    await userEvent.type(
      await screen.findByRole('textbox', { name: new RegExp(t('inference.form.name')) }),
      'spark modeli',
    )
    await pickModel(/Qwen3.6/)
    expect(screen.getByText(t('inference.form.inferenceOnlyHint'))).toBeInTheDocument()
    expect(screen.getByRole('button', { name: t('inference.form.submit') })).toBeDisabled()
  })

  it('vLLM: an untouched share is not sent; it says so if the server raised it', async () => {
    // Live (2026-10-08, RTX 4060 8 GB): the 1.5B could not start with the default share.
    // The server raises the share to what the model needs; for that the form sends no share.
    useToastStore.setState({ toasts: [] })
    const { calls } = stubApi({
      '/v1/inference/options': options({ engine: 'vllm' }),
      '/v1/inference/sessions': page([]),
      '/v1/base-models': page([QWEN]),
      '/v1/models': page([]),
      '/v1/model-versions': page([]),
      'POST /v1/inference/sessions': { id: 'sess-9', status: 'queued', memory_fraction: 0.6 },
    })
    mount()
    await userEvent.type(
      await screen.findByRole('textbox', { name: new RegExp(t('inference.form.name')) }),
      'pay testi',
    )
    await pickModel(/Qwen2.5 0.5B/)
    await userEvent.click(screen.getByRole('button', { name: t('inference.form.prepare') }))
    await waitFor(() => expect(useToastStore.getState().toasts).toHaveLength(1))
    const post = calls.find((c) => c.method === 'POST' && c.path === '/v1/inference/sessions')
    const sent = (post?.body as { config: Record<string, unknown> }).config
    expect(sent).toMatchObject({ max_model_len: 4096 })
    expect(sent).not.toHaveProperty('gpu_memory_utilization')
    expect(useToastStore.getState().toasts[0].description).toContain(
      t('inference.form.shareRaised', { share: '60%' }),
    )
  })

  it('vLLM: a share chosen by hand is sent as is', async () => {
    const { calls } = routes(options({ engine: 'vllm' }))
    mount()
    await userEvent.type(
      await screen.findByRole('textbox', { name: new RegExp(t('inference.form.name')) }),
      'elle pay',
    )
    await pickModel(/Qwen2.5 0.5B/)
    fireEvent.change(screen.getByRole('slider', { name: t('inference.form.memoryShare') }), {
      target: { value: '0.45' },
    })
    await userEvent.click(screen.getByRole('button', { name: t('inference.form.prepare') }))
    await waitFor(() =>
      expect(calls.some((c) => c.method === 'POST' && c.path === '/v1/inference/sessions')).toBe(
        true,
      ),
    )
    const post = calls.find((c) => c.method === 'POST' && c.path === '/v1/inference/sessions')
    expect((post?.body as { config: Record<string, unknown> }).config).toMatchObject({
      gpu_memory_utilization: 0.45,
    })
  })

  it('weights are chosen on a version with a merged export', async () => {
    // Benchmark (2026-10-13): serving without LoRA is 17% faster at 8 concurrent requests.
    const exportsFor = (call: { query: URLSearchParams }) =>
      page(
        call.query.get('model_version_id') === 'ver-merged'
          ? [
              {
                id: 'exp-1',
                target: 'vllm-ready',
                status: 'completed',
                finished_at: '2026-10-13T09:00:00Z',
                created_at: '2026-10-13T08:50:00Z',
              },
            ]
          : [{ id: 'exp-2', target: 'gguf', status: 'completed', created_at: '2026-10-13' }],
      )
    const { calls } = stubApi({
      '/v1/inference/options': options({ engine: 'vllm' }),
      '/v1/inference/sessions': page([]),
      '/v1/base-models': page([QWEN]),
      '/v1/models': page([{ id: 'mdl-1', name: 'soc', task_type: 'llm-sft' }]),
      '/v1/model-versions': page([
        { id: 'ver-merged', fine_tuned_model_id: 'mdl-1', version_no: 3, status: 'validated' },
        { id: 'ver-plain', fine_tuned_model_id: 'mdl-1', version_no: 2, status: 'validated' },
      ]),
      '/v1/exports': exportsFor,
      'POST /v1/inference/sessions': { id: 'sess-9', status: 'queued', memory_fraction: 0.4 },
    })
    mount()
    await userEvent.type(
      await screen.findByRole('textbox', { name: new RegExp(t('inference.form.name')) }),
      'birlesik',
    )
    await userEvent.click(
      screen.getByRole('radio', { name: t('inference.form.sources.model_version') }),
    )
    const pickVersion = async (name: RegExp) => {
      await userEvent.click(
        await screen.findByRole('button', { name: new RegExp(t('inference.form.modelVersion')) }),
      )
      await userEvent.click(await screen.findByRole('option', { name }))
    }

    // Version without an export: no choice, the user is told how to get one.
    await pickVersion(/v2/)
    expect(await screen.findByText(t('inference.form.weightsNoMerged'))).toBeInTheDocument()
    expect(
      screen.getByRole('link', { name: t('inference.form.weightsOpenVersion') }),
    ).toHaveAttribute('href', '/app/models/versions/ver-plain')
    expect(screen.queryByRole('radiogroup', { name: t('inference.form.weights') })).toBeNull()

    await pickVersion(/v3/)
    const group = await screen.findByRole('radiogroup', { name: t('inference.form.weights') })
    expect(group).toBeInTheDocument()
    expect(findRawKeys(document.body)).toEqual([])
    await userEvent.click(
      screen.getByRole('radio', { name: t('inference.form.weightChoices.adapter') }),
    )
    await userEvent.click(screen.getByRole('button', { name: t('inference.form.prepare') }))
    await waitFor(() =>
      expect(calls.some((c) => c.method === 'POST' && c.path === '/v1/inference/sessions')).toBe(
        true,
      ),
    )
    const post = calls.find((c) => c.method === 'POST' && c.path === '/v1/inference/sessions')
    expect(post?.body).toMatchObject({ model_version_id: 'ver-merged', weights: 'adapter' })
  })

  it('the automatic weight choice is not sent (compatible with an old server)', async () => {
    const { calls } = stubApi({
      '/v1/inference/options': options({ engine: 'vllm' }),
      '/v1/inference/sessions': page([]),
      '/v1/base-models': page([QWEN]),
      '/v1/models': page([{ id: 'mdl-1', name: 'soc', task_type: 'llm-sft' }]),
      '/v1/model-versions': page([
        { id: 'ver-merged', fine_tuned_model_id: 'mdl-1', version_no: 3, status: 'validated' },
      ]),
      '/v1/exports': page([
        {
          id: 'exp-1',
          target: 'merged-safetensors',
          status: 'completed',
          created_at: '2026-10-13',
        },
      ]),
      'POST /v1/inference/sessions': { id: 'sess-9', status: 'queued', memory_fraction: 0.4 },
    })
    mount()
    await userEvent.type(
      await screen.findByRole('textbox', { name: new RegExp(t('inference.form.name')) }),
      'otomatik',
    )
    await userEvent.click(
      screen.getByRole('radio', { name: t('inference.form.sources.model_version') }),
    )
    await userEvent.click(
      await screen.findByRole('button', { name: new RegExp(t('inference.form.modelVersion')) }),
    )
    await userEvent.click(await screen.findByRole('option', { name: /v3/ }))
    await screen.findByRole('radiogroup', { name: t('inference.form.weights') })
    await userEvent.click(screen.getByRole('button', { name: t('inference.form.prepare') }))
    await waitFor(() =>
      expect(calls.some((c) => c.method === 'POST' && c.path === '/v1/inference/sessions')).toBe(
        true,
      ),
    )
    const post = calls.find((c) => c.method === 'POST' && c.path === '/v1/inference/sessions')
    expect(post?.body).not.toHaveProperty('weights')
  })

  it('with a TensorRT-LLM image the engine is chosen; vLLM settings are hidden, the engine goes into the body', async () => {
    const { calls } = routes(options({ engine: 'vllm', engines: ['vllm', 'tensorrt-llm'] }))
    mount()
    await userEvent.type(
      await screen.findByRole('textbox', { name: new RegExp(t('inference.form.name')) }),
      'trt deneme',
    )
    await pickModel(/Qwen2.5 0.5B/)
    const group = screen.getByRole('radiogroup', { name: t('inference.form.engine') })
    expect(group).toBeInTheDocument()
    // The advanced settings panel (`<details>`) carries its content even when closed.
    expect(screen.getByText(t('inference.form.enforceEager'))).toBeInTheDocument()

    await userEvent.click(
      screen.getByRole('radio', { name: t('inference.form.engineChoices.tensorrt-llm') }),
    )
    expect(screen.getByText(t('inference.form.engineTrtNote'))).toBeInTheDocument()
    expect(screen.queryByText(t('inference.form.enforceEager'))).toBeNull()
    expect(findRawKeys(document.body)).toEqual([])
    await userEvent.click(screen.getByRole('button', { name: t('inference.form.prepare') }))
    await waitFor(() =>
      expect(calls.some((c) => c.method === 'POST' && c.path === '/v1/inference/sessions')).toBe(
        true,
      ),
    )
    const post = calls.find((c) => c.method === 'POST' && c.path === '/v1/inference/sessions')
    expect(post?.body).toMatchObject({ engine: 'tensorrt-llm', base_model_id: 'bm-qwen' })
    expect((post?.body as { config: Record<string, unknown> }).config).toMatchObject({
      enforce_eager: false,
      attention_backend: null,
    })
  })

  it('without a TensorRT-LLM image the engine choice is hidden and not sent', async () => {
    const { calls } = routes(options({ engine: 'vllm', engines: ['vllm'] }))
    mount()
    await userEvent.type(
      await screen.findByRole('textbox', { name: new RegExp(t('inference.form.name')) }),
      'yalniz vllm',
    )
    await pickModel(/Qwen2.5 0.5B/)
    expect(screen.queryByRole('radiogroup', { name: t('inference.form.engine') })).toBeNull()
    await userEvent.click(screen.getByRole('button', { name: t('inference.form.prepare') }))
    await waitFor(() =>
      expect(calls.some((c) => c.method === 'POST' && c.path === '/v1/inference/sessions')).toBe(
        true,
      ),
    )
    const post = calls.find((c) => c.method === 'POST' && c.path === '/v1/inference/sessions')
    expect(post?.body).not.toHaveProperty('engine')
  })

  it('a share above the cap on unified memory cannot be sent', async () => {
    routes(
      options({
        engine: 'vllm',
        unified_memory: true,
        memory_fraction_cap: 0.5,
        // An open session holds 0.4; another default 0.4 no longer fits.
        resident_fraction: 0.4,
      }),
    )
    mount()
    await userEvent.type(
      await screen.findByRole('textbox', { name: new RegExp(t('inference.form.name')) }),
      'ikinci oturum',
    )
    await pickModel(/Qwen2.5 0.5B/)
    expect(
      await screen.findByText(t('inference.form.memoryOverbooked', { room: '10%', cap: '50%' })),
    ).toBeInTheDocument()
    await waitFor(() =>
      expect(screen.getByRole('button', { name: t('inference.form.submit') })).toBeDisabled(),
    )
  })

  it('with multiple slots the memory held by running jobs is also subtracted from the session share', async () => {
    routes(
      options({
        engine: 'vllm',
        unified_memory: true,
        memory_fraction_cap: 0.8,
        resident_fraction: 0,
        // Running trainings reserved half of the pool; the budget is 83% of the pool.
        jobs_reserved_fraction: 0.5,
        memory_budget_fraction: 0.83,
      }),
    )
    mount()
    await userEvent.type(
      await screen.findByRole('textbox', { name: new RegExp(t('inference.form.name')) }),
      'egitim yaninda oturum',
    )
    await pickModel(/Qwen2.5 0.5B/)
    expect(
      await screen.findByText(
        t('inference.form.memoryOverbookedJobs', { room: '33%', jobs: '50%' }),
      ),
    ).toBeInTheDocument()
    await waitFor(() =>
      expect(screen.getByRole('button', { name: t('inference.form.submit') })).toBeDisabled(),
    )
  })

  it("with several GPU cards the share comes from the chosen card's usage; the card goes with the request", async () => {
    const { calls } = routes(
      options({
        engine: 'vllm',
        // The auto-selected card (card 1) is empty.
        resident_fraction: 0,
        devices: [
          {
            index: 0,
            name: 'NVIDIA GeForce RTX 4090',
            memory_total_mb: 24_564,
            resident_fraction: 0.7,
          },
          {
            index: 1,
            name: 'NVIDIA GeForce RTX 3060',
            memory_total_mb: 12_288,
            resident_fraction: 0,
          },
        ],
      }),
    )
    mount()
    await userEvent.type(
      await screen.findByRole('textbox', { name: new RegExp(t('inference.form.name')) }),
      'iki kart',
    )
    await pickModel(/Qwen2.5 0.5B/)
    const submit = screen.getByRole('button', { name: t('inference.form.submit') })
    expect(submit).toBeEnabled()

    // On card 0 sessions hold 70%: a 40% share does not fit, the form locks.
    await userEvent.click(
      screen.getByRole('button', { name: new RegExp(t('gpuDevices.label') as string) }),
    )
    await userEvent.click(
      await screen.findByRole('option', { name: /GPU 0 · NVIDIA GeForce RTX 4090/ }),
    )
    expect(screen.getByRole('button', { name: t('inference.form.submit') })).toBeDisabled()

    await userEvent.click(
      screen.getByRole('button', { name: new RegExp(t('gpuDevices.label') as string) }),
    )
    await userEvent.click(
      await screen.findByRole('option', { name: /GPU 1 · NVIDIA GeForce RTX 3060/ }),
    )
    await userEvent.click(screen.getByRole('button', { name: t('inference.form.submit') }))
    await waitFor(() =>
      expect(
        calls.find((c) => c.method === 'POST' && c.path === '/v1/inference/sessions')?.body,
      ).toMatchObject({ device_index: 1 }),
    )
  })

  describe('local GGUF model (llama.cpp)', () => {
    const GGUF = {
      ...baseModel('bm-gguf', 'XiYan SQL', ['inference'], ''),
      hf_id: null,
      local_path: '/srv/models/xiyan-Q4_K_M.gguf',
      source: 'local',
      weights_format: 'gguf',
      weights_bytes: 1_929_899_712,
      weights_quantization: 'Q4_K_M',
    }

    function ggufRoutes(opts: InferenceOptions) {
      return stubApi({
        '/v1/inference/options': opts,
        '/v1/inference/sessions': page([]),
        '/v1/base-models': page([QWEN, GGUF]),
        '/v1/models': page([]),
        '/v1/model-versions': page([]),
        'POST /v1/inference/sessions': { id: 'sess-g', status: 'queued', memory_fraction: 0.3 },
      })
    }

    it('NVIDIA: opens with llama.cpp; the vLLM share, engine choice and dtype are hidden, no engine in the body', async () => {
      const { calls } = ggufRoutes(
        options({ engine: 'vllm', engines: ['vllm', 'tensorrt-llm', 'llama.cpp'] }),
      )
      mount()
      await userEvent.type(
        await screen.findByRole('textbox', { name: new RegExp(t('inference.form.name')) }),
        'gguf deneme',
      )
      await pickModel(/XiYan SQL · .* · GGUF Q4_K_M/)

      expect(await screen.findByTestId('gguf-note')).toHaveTextContent('Q4_K_M')
      expect(screen.queryByRole('slider', { name: t('inference.form.memoryShare') })).toBeNull()
      expect(screen.queryByRole('radiogroup', { name: t('inference.form.engine') })).toBeNull()
      expect(screen.queryByText(t('inference.form.dtype'))).toBeNull()
      expect(screen.getByText(t('inference.form.maxNumSeqs'))).toBeInTheDocument()
      expect(findRawKeys(document.body)).toEqual([])

      await userEvent.click(screen.getByRole('button', { name: t('inference.form.submit') }))
      await waitFor(() =>
        expect(calls.some((c) => c.method === 'POST' && c.path === '/v1/inference/sessions')).toBe(
          true,
        ),
      )
      const call = calls.find((c) => c.method === 'POST' && c.path === '/v1/inference/sessions')
      expect(call?.body).toMatchObject({ base_model_id: 'bm-gguf' })
      expect(call?.body).not.toHaveProperty('engine')
    })

    it('without an engine the reason is stated and the session cannot be opened', async () => {
      ggufRoutes(options({ engine: 'vllm', engines: ['vllm'] }))
      mount()
      await userEvent.type(
        await screen.findByRole('textbox', { name: new RegExp(t('inference.form.name')) }),
        'gguf deneme',
      )
      await pickModel(/XiYan SQL/)
      expect(await screen.findByTestId('gguf-unavailable')).toHaveTextContent(
        'make build-inference-llamacpp',
      )
      expect(screen.getByRole('button', { name: t('inference.form.submit') })).toBeDisabled()
    })

    it("Mac: with llama-server on the host the 'vLLM only' block does not apply to GGUF", async () => {
      ggufRoutes(options({ engine: 'transformers', engines: ['transformers', 'llama.cpp'] }))
      mount()
      await userEvent.type(
        await screen.findByRole('textbox', { name: new RegExp(t('inference.form.name')) }),
        'mac gguf',
      )
      await pickModel(/XiYan SQL/)
      expect(screen.queryByText(t('inference.form.inferenceOnlyHint'))).toBeNull()
      expect(screen.queryByText(t('inference.form.transformersNote'))).toBeNull()
      expect(screen.getByRole('button', { name: t('inference.form.submit') })).toBeEnabled()
    })

    it('a catalog admin sees the link to add a local model, a researcher does not', async () => {
      ggufRoutes(options())
      const { unmount } = mount()
      await screen.findByRole('button', { name: new RegExp(t('inference.form.baseModel')) })
      expect(screen.queryByRole('link', { name: t('inference.form.addLocalModel') })).toBeNull()
      unmount()

      useAuthStore.setState({
        user: {
          id: 'u-admin',
          email: 'admin@example.com',
          display_name: 'Admin',
          is_active: true,
          last_login_at: null,
          roles: ['admin'],
        },
        isReady: true,
      })
      mount()
      expect(
        await screen.findByRole('link', { name: t('inference.form.addLocalModel') }),
      ).toHaveAttribute('href', '/app/hardware?local=1')
    })
  })

  it('no card picker on a single card and the request carries no card', async () => {
    const { calls } = routes(options({ engine: 'vllm' }))
    mount()
    await userEvent.type(
      await screen.findByRole('textbox', { name: new RegExp(t('inference.form.name')) }),
      'tek kart',
    )
    await pickModel(/Qwen2.5 0.5B/)
    expect(screen.queryByTestId('gpu-device-select')).toBeNull()
    await userEvent.click(screen.getByRole('button', { name: t('inference.form.submit') }))
    await waitFor(() =>
      expect(calls.some((c) => c.method === 'POST' && c.path === '/v1/inference/sessions')).toBe(
        true,
      ),
    )
    const body = calls.find((c) => c.method === 'POST' && c.path === '/v1/inference/sessions')?.body
    expect(body).not.toHaveProperty('device_index')
  })
})

function escapeRe(text: string): string {
  return text.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')
}

/** Pick from a Field-labelled listbox (label first, required asterisk last). */
async function choose(label: string, option: string | RegExp) {
  await userEvent.click(screen.getByRole('button', { name: new RegExp(`^${escapeRe(label)}`) }))
  await userEvent.click(await screen.findByRole('option', { name: option }))
}

function toggle(label: string): HTMLElement {
  return screen.getByRole('switch', { name: new RegExp(`^${escapeRe(label)}`) })
}

const SPARK_CONFIG: InferenceSessionConfig = {
  ...CONFIG,
  max_model_len: 32768,
  gpu_memory_utilization: 0.6,
  max_num_seqs: 4,
}

describe('Inference session: preset and engine settings', () => {
  beforeEach(() => {
    signInAsResearcher()
    useToastStore.setState({ toasts: [] })
  })
  afterEach(() => vi.unstubAllGlobals())

  const SPARK_OPTIONS = options({
    engine: 'vllm',
    presets: [
      { key: 'default', engine: 'vllm', base_model_hf_id: null, config: CONFIG, source: null },
      {
        key: 'spark-qwen36-nvfp4',
        engine: 'vllm',
        base_model_hf_id: 'nvidia/Qwen3.6-35B-A3B-NVFP4',
        config: SPARK_CONFIG,
        source: 'NVIDIA forumu',
      },
    ],
  })

  it('the preset chooses the model; every setting changed by hand goes into the body', async () => {
    const { calls } = routes(SPARK_OPTIONS)
    mount()
    await userEvent.type(
      await screen.findByRole('textbox', { name: new RegExp(t('inference.form.name')) }),
      'spark tam ayar',
    )
    await pickModel(/Qwen2.5 0.5B/)

    // Preset written for a model: that model in the catalog is selected automatically.
    await choose(t('inference.form.preset'), 'DGX Spark · Qwen3.6-35B-A3B NVFP4')
    const baseSelect = screen.getByRole('button', {
      name: new RegExp(`^${escapeRe(t('inference.form.baseModel'))}`),
    })
    expect(baseSelect).toHaveTextContent('Qwen3.6 35B NVFP4')
    expect(
      screen.getByText(t('inference.form.presetSource', { source: 'NVIDIA forumu' })),
    ).toBeInTheDocument()
    const mismatch = t('inference.form.presetModel', { model: 'nvidia/Qwen3.6-35B-A3B-NVFP4' })
    expect(screen.queryByText(mismatch)).toBeNull()
    expect(screen.getByRole('spinbutton', { name: t('inference.form.maxModelLen') })).toHaveValue(
      32768,
    )

    // If another model is chosen, the user is told the preset may not fit it.
    await pickModel(/Qwen2.5 0.5B/)
    expect(screen.getByText(mismatch)).toBeInTheDocument()
    await pickModel(/Qwen3.6/)
    expect(screen.queryByText(mismatch)).toBeNull()

    fireEvent.change(screen.getByRole('spinbutton', { name: t('inference.form.maxModelLen') }), {
      target: { value: '16384' },
    })
    fireEvent.change(screen.getByRole('spinbutton', { name: t('inference.form.ttl') }), {
      target: { value: '60' },
    })
    fireEvent.change(screen.getByRole('spinbutton', { name: t('inference.form.maxNumSeqs') }), {
      target: { value: '16' },
    })
    await choose(t('inference.form.kvCacheDtype'), 'fp8')
    await choose(t('inference.form.dtype'), 'bfloat16')

    for (const label of [
      'inference.form.trustRemoteCode',
      'inference.form.prefixCaching',
      'inference.form.chunkedPrefill',
      'inference.form.languageModelOnly',
      'inference.form.enforceEager',
    ]) {
      await userEvent.click(toggle(t(label)))
    }
    expect(toggle(t('inference.form.trustRemoteCode'))).toHaveAttribute('aria-checked', 'true')
    expect(toggle(t('inference.form.prefixCaching'))).toHaveAttribute('aria-checked', 'false')
    await choose(t('inference.form.attentionBackend'), 'flashinfer')
    await choose(t('inference.form.moeBackend'), 'marlin')
    await choose(t('inference.form.reasoningParser'), 'qwen3')

    // Without a tool-call parser, automatic tool choice cannot be enabled; removing
    // the parser also turns the choice off.
    const autoTool = () => toggle(t('inference.form.autoToolChoice'))
    expect(autoTool()).toBeDisabled()
    await choose(t('inference.form.toolCallParser'), 'hermes')
    await userEvent.click(autoTool())
    expect(autoTool()).toHaveAttribute('aria-checked', 'true')
    await choose(t('inference.form.toolCallParser'), t('inference.form.auto'))
    expect(autoTool()).toBeDisabled()
    expect(autoTool()).toHaveAttribute('aria-checked', 'false')
    await choose(t('inference.form.toolCallParser'), 'hermes')
    await userEvent.click(autoTool())

    await userEvent.click(screen.getByRole('button', { name: t('inference.form.submit') }))
    expect(await screen.findByText('oturum sayfasi')).toBeInTheDocument()
    const post = calls.find((c) => c.method === 'POST' && c.path === '/v1/inference/sessions')
    // The slider was not touched: no share is sent, the server takes the preset's.
    const presetConfig: Partial<InferenceSessionConfig> = { ...SPARK_CONFIG }
    delete presetConfig.gpu_memory_utilization
    expect(post?.body).toEqual({
      project_id: PROJECT_ID,
      name: 'spark tam ayar',
      base_model_id: 'bm-nvfp4',
      preset: 'spark-qwen36-nvfp4',
      ttl_minutes: 60,
      config: {
        ...presetConfig,
        max_model_len: 16384,
        max_num_seqs: 16,
        kv_cache_dtype: 'fp8',
        dtype: 'bfloat16',
        trust_remote_code: true,
        enable_prefix_caching: false,
        enable_chunked_prefill: false,
        language_model_only: true,
        enforce_eager: true,
        attention_backend: 'flashinfer',
        moe_backend: 'marlin',
        reasoning_parser: 'qwen3',
        tool_call_parser: 'hermes',
        enable_auto_tool_choice: true,
      },
    })
    expect(useToastStore.getState().toasts.at(-1)).toMatchObject({
      tone: 'ok',
      title: t('inference.form.started'),
    })
  })

  it('changing the preset resets the manual changes', async () => {
    routes(SPARK_OPTIONS)
    mount()
    await pickModel(/Qwen2.5 0.5B/)
    const context = () => screen.getByRole('spinbutton', { name: t('inference.form.maxModelLen') })
    fireEvent.change(context(), { target: { value: '2048' } })
    expect(context()).toHaveValue(2048)
    await choose(t('inference.form.preset'), 'DGX Spark · Qwen3.6-35B-A3B NVFP4')
    expect(context()).toHaveValue(32768)
    await choose(t('inference.form.preset'), t('inference.form.presets.default'))
    expect(context()).toHaveValue(4096)
  })

  it('TensorRT-LLM: only the reasoning parser is chosen and goes into the body', async () => {
    const { calls } = routes(options({ engine: 'vllm', engines: ['vllm', 'tensorrt-llm'] }))
    mount()
    await userEvent.type(
      await screen.findByRole('textbox', { name: new RegExp(t('inference.form.name')) }),
      'trt dusunme',
    )
    await pickModel(/Qwen2.5 0.5B/)
    await userEvent.click(
      screen.getByRole('radio', { name: t('inference.form.engineChoices.tensorrt-llm') }),
    )
    expect(screen.queryByText(t('inference.form.attentionBackend'))).toBeNull()
    await choose(t('inference.form.reasoningParser'), 'deepseek_r1')
    await userEvent.click(screen.getByRole('button', { name: t('inference.form.prepare') }))
    await waitFor(() => expect(useToastStore.getState().toasts).toHaveLength(1))
    // "Hazirla" (prepare): user stays on the list, told it is preparing in the background.
    expect(useToastStore.getState().toasts[0]).toMatchObject({
      title: t('inference.form.started'),
      description: t('inference.form.preparedHint'),
    })
    expect(screen.queryByText('oturum sayfasi')).toBeNull()
    const post = calls.find((c) => c.method === 'POST' && c.path === '/v1/inference/sessions')
    expect(post?.body).toMatchObject({ engine: 'tensorrt-llm' })
    expect((post?.body as { config: InferenceSessionConfig }).config.reasoning_parser).toBe(
      'deepseek_r1',
    )
  })

  it('if the server rejects, the reason shows in the dialog; no redirect', async () => {
    const { calls } = stubApi({
      '/v1/inference/options': options({ engine: 'vllm' }),
      '/v1/inference/sessions': page([]),
      '/v1/base-models': page([QWEN]),
      '/v1/models': page([]),
      '/v1/model-versions': page([]),
      'POST /v1/inference/sessions': apiError(
        409,
        'session_quota_reached',
        'Bu projede en fazla iki oturum acik olabilir.',
      ),
    })
    mount()
    await userEvent.type(
      await screen.findByRole('textbox', { name: new RegExp(t('inference.form.name')) }),
      'ucuncu oturum',
    )
    await pickModel(/Qwen2.5 0.5B/)
    await userEvent.click(screen.getByRole('button', { name: t('inference.form.submit') }))
    expect(
      await screen.findByText('Bu projede en fazla iki oturum acik olabilir.'),
    ).toBeInTheDocument()
    expect(screen.queryByText('oturum sayfasi')).toBeNull()
    expect(screen.getByRole('button', { name: t('inference.form.submit') })).toBeEnabled()
    expect(useToastStore.getState().toasts).toHaveLength(0)
    expect(calls.filter((c) => c.method === 'POST')).toHaveLength(1)
  })
})
