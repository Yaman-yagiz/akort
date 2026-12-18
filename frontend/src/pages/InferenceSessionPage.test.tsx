import { fireEvent, screen, waitFor, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { Route, Routes } from 'react-router-dom'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { useToastStore } from '@/components/ui/feedback'
import i18n from '@/i18n'
import { guidePath } from '@/lib/guideSections'
import { renderWithProviders } from '@/test/utils'
import { formatNumber, formatVram } from '@/lib/format'
import { findRawKeys } from '@/test/rawKeys'
import {
  PROJECT_ID,
  apiError,
  page,
  signInAsResearcher,
  stubApi,
} from '@/components/domain/lifecycle.testing'
import { useAuthStore } from '@/store/auth'
import { useUiStore } from '@/store/ui'
import { chatKey, useInferenceChatStore } from '@/store/inferenceChat'
import { useDeleteInferenceSession, useInferenceLogs, useInferenceSession } from '@/hooks/queries'
import type {
  InferenceBenchmark,
  InferenceSession,
  RagCorpus,
  RagIndex,
  RagSearchResult,
} from '@/lib/types'
import InferencePage from './InferencePage'
import InferenceSessionPage from './InferenceSessionPage'

const t = (key: string, options?: Record<string, unknown>) => i18n.t(key, options)

const SESSION_ID = 'sess-1'

function makeSession(overrides: Partial<InferenceSession> = {}): InferenceSession {
  return {
    id: SESSION_ID,
    project_id: PROJECT_ID,
    name: 'qwen deneme',
    base_model_id: 'bm-1',
    model_version_id: null,
    source_json: { kind: 'base_model', label: 'Qwen2.5 0.5B Instruct', base_model_ref: 'q' },
    engine: 'transformers',
    provider_kind: 'local-process',
    config_json: {
      max_model_len: 2048,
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
    },
    served_model_name: 'qwen2-5-0-5b-instruct',
    status: 'ready',
    ttl_minutes: 120,
    expires_at: new Date(Date.now() + 45 * 60_000).toISOString(),
    started_at: '2026-10-01T10:00:00Z',
    ready_at: '2026-10-01T10:00:20Z',
    stopped_at: null,
    stop_requested_at: null,
    memory_fraction: 0,
    load_seconds: 19.6,
    error_code: null,
    error_message: null,
    failure: null,
    created_at: '2026-10-01T10:00:00Z',
    base_path: `/api/v1/inference/sessions/${SESSION_ID}/v1`,
    ...overrides,
  }
}

const BENCHMARK: InferenceBenchmark = {
  id: 'bench-1',
  project_id: PROJECT_ID,
  session_id: SESSION_ID,
  session_snapshot_json: {},
  config_json: {
    concurrency_levels: [1, 4],
    requests_per_level: 8,
    input_tokens: 512,
    output_tokens: 64,
    shared_prefix: false,
  },
  status: 'completed',
  results_json: {
    levels: [
      {
        concurrency: 1,
        requests: 8,
        succeeded: 8,
        failed: 0,
        errors: [],
        wall_seconds: 12,
        ttft_ms: { p50: 80.4, p95: 120.2, mean: 90 },
        latency_ms: { p50: 1500, p95: 1700 },
        decode_tok_s_per_stream: 42.1,
        output_tok_s_total: 40.5,
        prompt_tokens_mean: 498,
        completion_tokens_mean: 64,
        speedup_vs_1: 1,
      },
      {
        concurrency: 4,
        requests: 8,
        succeeded: 7,
        failed: 1,
        errors: ['HTTP 500: kapasite'],
        wall_seconds: 6,
        ttft_ms: { p50: 210, p95: 400 },
        latency_ms: { p50: 2900, p95: 3300 },
        decode_tok_s_per_stream: 23.4,
        output_tok_s_total: 74.6,
        prompt_tokens_mean: 498,
        completion_tokens_mean: 64,
        speedup_vs_1: 1.84,
      },
    ],
  },
  error_message: null,
  failure: null,
  started_at: '2026-10-01T10:05:00Z',
  finished_at: '2026-10-01T10:06:00Z',
  created_at: '2026-10-01T10:05:00Z',
}

/** Streaming response: an OpenAI-style SSE body. */
function sse(events: string[]): Response {
  const encoder = new TextEncoder()
  return new Response(
    new ReadableStream<Uint8Array>({
      start(controller) {
        for (const event of events) controller.enqueue(encoder.encode(`data: ${event}\n\n`))
        controller.close()
      },
    }),
    { status: 200, headers: { 'content-type': 'text/event-stream' } },
  )
}

function routes(session: InferenceSession, extra: Record<string, unknown> = {}) {
  // `unstubAllGlobals` also removes the ResizeObserver mock from setup;
  // the measurement chart (ResponsiveContainer) needs it.
  vi.stubGlobal(
    'ResizeObserver',
    class {
      observe(): void {}
      unobserve(): void {}
      disconnect(): void {}
    },
  )
  return stubApi({
    [`/v1/inference/sessions/${SESSION_ID}`]: session,
    [`/v1/inference/sessions/${SESSION_ID}/logs`]: {
      session_id: SESSION_ID,
      status: session.status,
      log_tail: '[serve] Listening: 127.0.0.1:41234',
    },
    '/v1/inference/benchmarks': [BENCHMARK],
    '/v1/inference/sessions': page([session]),
    '/v1/evaluation-suites': [],
    ...extra,
  })
}

function mount() {
  return renderWithProviders(
    <Routes>
      <Route path="/app/inference/:sessionId" element={<InferenceSessionPage />} />
      <Route path="/app/inference" element={<p>liste</p>} />
    </Routes>,
    { route: `/app/inference/${SESSION_ID}` },
  )
}

describe('Inference session page', () => {
  beforeEach(() => {
    signInAsResearcher()
    useUiStore.setState({ activeProjectId: PROJECT_ID })
    useInferenceChatStore.setState({ chats: {} })
    sessionStorage.clear()
  })
  afterEach(() => vi.unstubAllGlobals())

  it('chat arrives as a stream; measurements are written under the answer', async () => {
    const { calls } = routes(makeSession(), {
      [`POST /v1/inference/sessions/${SESSION_ID}/v1/chat/completions`]: () =>
        sse([
          '{"choices":[{"delta":{"content":"Ankara"}}]}',
          '{"choices":[{"delta":{"content":"."},"finish_reason":"stop"}]}',
          '{"choices":[],"usage":{"prompt_tokens":12,"completion_tokens":3}}',
          '[DONE]',
        ]),
    })
    mount()
    const box = await screen.findByRole('textbox', { name: t('inference.playground.message') })
    await userEvent.type(box, 'Başkent neresi?')
    await userEvent.click(screen.getByRole('button', { name: t('inference.playground.send') }))

    expect(await screen.findByText('Ankara.')).toBeInTheDocument()
    expect(await screen.findByTestId('turn-stats')).toHaveTextContent(/3/)
    const call = calls.find((c) => c.path.endsWith('/v1/chat/completions'))
    expect(call?.body).toMatchObject({
      stream: true,
      messages: [{ role: 'user', content: 'Başkent neresi?' }],
    })
    // The model field does not come from the client; the proxy pins it to the session's model.
    expect((call?.body as Record<string, unknown>).model).toBeUndefined()
    expect(findRawKeys(document.body)).toEqual([])
  })

  it('generation settings are explained; temperature and top-p go into the request', async () => {
    const { calls } = routes(makeSession(), {
      [`POST /v1/inference/sessions/${SESSION_ID}/v1/chat/completions`]: () =>
        sse(['{"choices":[{"delta":{"content":"Tamam"},"finish_reason":"stop"}]}', '[DONE]']),
    })
    mount()
    // Each field says below it what it does; concepts (context, token) are in a collapsible box.
    expect(await screen.findByText(t('inference.playground.temperatureHint'))).toBeInTheDocument()
    expect(screen.getByText(t('inference.playground.topPHint'))).toBeInTheDocument()
    expect(screen.getByText(t('inference.playground.systemHint'))).toBeInTheDocument()
    await userEvent.click(screen.getByText(t('inference.playground.help.title')))
    expect(
      screen.getByText(t('inference.playground.help.context', { max: formatNumber(2048) })),
    ).toBeVisible()
    expect(
      screen
        .getAllByRole('link', { name: t('docs.readMore') })
        .map((link) => link.getAttribute('href')),
    ).toEqual(
      expect.arrayContaining(['/app/docs/cikarim', guidePath('chatWithDocuments', i18n.language)]),
    )

    const topP = screen.getByRole('spinbutton', { name: t('inference.playground.topP') })
    fireEvent.change(topP, { target: { value: '0.9' } })
    await userEvent.type(
      screen.getByRole('textbox', { name: t('inference.playground.message') }),
      'Merhaba',
    )
    await userEvent.click(screen.getByRole('button', { name: t('inference.playground.send') }))
    expect(await screen.findByText('Tamam')).toBeInTheDocument()
    const call = calls.find((c) => c.path.endsWith('/v1/chat/completions'))
    expect(call?.body).toMatchObject({ temperature: 0.7, top_p: 0.9 })
    expect(findRawKeys(document.body)).toEqual([])
  })

  it('the system prompt goes with each message as it is at that moment; after a change the next request carries the new one', async () => {
    // User report: changed it to "English", then "Italian"; the answer did not change.
    let answer = 0
    const { calls } = routes(makeSession(), {
      [`POST /v1/inference/sessions/${SESSION_ID}/v1/chat/completions`]: () => {
        answer += 1
        return sse([
          `{"choices":[{"delta":{"content":"cevap ${answer}"},"finish_reason":"stop"}]}`,
          '[DONE]',
        ])
      },
    })
    mount()
    const system = await screen.findByRole('textbox', { name: t('inference.playground.system') })
    const box = screen.getByRole('textbox', { name: t('inference.playground.message') })
    const send = async (text: string) => {
      await userEvent.type(box, text)
      await userEvent.click(screen.getByRole('button', { name: t('inference.playground.send') }))
    }

    await userEvent.type(system, 'Answer in English.')
    await send('Soru bir')
    expect(await screen.findByText('cevap 1')).toBeInTheDocument()
    await userEvent.clear(system)
    await userEvent.type(system, 'Rispondi in italiano.')
    await send('Soru iki')
    expect(await screen.findByText('cevap 2')).toBeInTheDocument()

    const bodies = calls
      .filter((c) => c.path.endsWith('/v1/chat/completions'))
      .map((c) => (c.body as { messages: Array<{ role: string; content: string }> }).messages)
    expect(bodies[0][0]).toEqual({ role: 'system', content: 'Answer in English.' })
    expect(bodies[1][0]).toEqual({ role: 'system', content: 'Rispondi in italiano.' })
    // The history goes too: the previous question and answer are in the second request.
    expect(bodies[1].map((m) => m.content)).toEqual([
      'Rispondi in italiano.',
      'Soru bir',
      'cevap 1',
      'Soru iki',
    ])
  })

  it('when the prompt changes mid-conversation it reminds about the effect of the history', async () => {
    routes(makeSession(), {
      [`POST /v1/inference/sessions/${SESSION_ID}/v1/chat/completions`]: () =>
        sse(['{"choices":[{"delta":{"content":"Tamam"},"finish_reason":"stop"}]}', '[DONE]']),
    })
    mount()
    const system = await screen.findByRole('textbox', { name: t('inference.playground.system') })
    const note = () => screen.queryByText(t('inference.playground.systemChanged'))
    await userEvent.type(system, 'Answer in English.')
    expect(note()).toBeNull() // no answer yet
    await userEvent.type(
      screen.getByRole('textbox', { name: t('inference.playground.message') }),
      'Merhaba',
    )
    await userEvent.click(screen.getByRole('button', { name: t('inference.playground.send') }))
    expect(await screen.findByText('Tamam')).toBeInTheDocument()
    expect(note()).toBeNull() // the answer was generated with the same prompt
    await userEvent.type(system, ' Rispondi in italiano.')
    expect(note()).toBeInTheDocument()
    await userEvent.click(screen.getByRole('button', { name: t('inference.playground.clear') }))
    expect(note()).toBeNull()
  })

  it('chat with documents: choosing an index runs a search, the prompt comes from the server, sources under the answer', async () => {
    const corpus: RagCorpus = {
      id: 'corpus-1',
      project_id: PROJECT_ID,
      name: 'hukuk-korpusu',
      description: null,
      source_dataset_version_id: null,
      text_field: 'text',
      chunk_size: 512,
      chunk_overlap: 64,
      chunk_count: 2,
      created_at: '2026-10-03T10:00:00Z',
    }
    const index = (id: string, status: RagIndex['status']): RagIndex => ({
      id,
      corpus_id: corpus.id,
      label: id === 'index-1' ? 'bge-m3' : 'yarim',
      model_ref: 'BAAI/bge-m3',
      dimensions: 1024,
      normalized: true,
      status,
      embedded_count: 2,
      error_message: null,
      started_at: null,
      finished_at: null,
    })
    const found: RagSearchResult = {
      hits: [
        {
          ordinal: 7,
          score: 0.91,
          text: 'Kiracı, fesih bildirimini yazılı yapar.',
          context: 'Borçlar Kanunu m.347',
          source_row: 3,
        },
      ],
      prompt: {
        system: 'Yalnız verilen parçalara dayanarak cevap ver.',
        user: 'Parçalar: …\nSoru: Fesih nasıl yapılır?',
      },
      retrieval_mode: 'vector',
      reranked: false,
      embedding_session_id: 'emb-1',
      rerank_session_id: null,
      index_id: 'index-1',
      corpus_id: corpus.id,
      latency_ms: 42,
    }
    const { calls } = routes(makeSession(), {
      '/v1/rag/corpora': page([corpus]),
      [`/v1/rag/corpora/${corpus.id}/indexes`]: [
        index('index-1', 'ready'),
        index('index-2', 'running'),
      ],
      'POST /v1/rag/indexes/index-1/search': found,
      'POST /v1/rag/grounding': { support: 0.5, content_words: 2, unsupported_numbers: ['8'] },
      [`POST /v1/inference/sessions/${SESSION_ID}/v1/chat/completions`]: () =>
        sse([
          '{"choices":[{"delta":{"content":"Yazılı bildirimle."},"finish_reason":"stop"}]}',
          '[DONE]',
        ]),
    })
    mount()
    await userEvent.click(await screen.findByRole('button', { name: t('inference.rag.corpus') }))
    await userEvent.click(await screen.findByRole('option', { name: 'hukuk-korpusu' }))
    await userEvent.click(await screen.findByRole('button', { name: t('inference.rag.index') }))
    // An index that is not ready is not offered.
    expect(screen.queryByRole('option', { name: /yarim/ })).toBeNull()
    await userEvent.click(await screen.findByRole('option', { name: /bge-m3 · BAAI\/bge-m3/ }))

    await userEvent.type(
      screen.getByRole('textbox', { name: t('inference.playground.message') }),
      'Fesih nasıl yapılır?',
    )
    await userEvent.click(screen.getByRole('button', { name: t('inference.playground.send') }))
    expect(await screen.findByText('Yazılı bildirimle.')).toBeInTheDocument()

    const searched = calls.find((c) => c.path === '/v1/rag/indexes/index-1/search')
    expect(searched?.body).toMatchObject({
      query: 'Fesih nasıl yapılır?',
      top_k: 5,
      retrieval_mode: 'vector',
      rerank: false,
    })
    // The prompt is the same as in the end-to-end evaluation: the text built by the server is sent.
    const chat = calls.find((c) => c.path.endsWith('/v1/chat/completions'))
    expect((chat?.body as { messages: unknown[] }).messages).toEqual([
      { role: 'system', content: found.prompt.system },
      { role: 'user', content: found.prompt.user },
    ])
    // On screen the question stays plain; the sources are below the answer.
    expect(screen.getByText('Fesih nasıl yapılır?')).toBeInTheDocument()
    // The answer is checked against the chunks; a number not in the sources is flagged.
    const grounding = await screen.findByTestId('turn-grounding')
    expect(grounding).toHaveTextContent(t('inference.rag.unsupportedNumbers', { numbers: '8' }))
    const checked = calls.find((c) => c.path === '/v1/rag/grounding')
    expect(checked?.body).toEqual({
      answer: 'Yazılı bildirimle.',
      contexts: ['Kiracı, fesih bildirimini yazılı yapar.'],
    })
    const sources = screen.getByTestId('turn-sources')
    expect(sources).toHaveTextContent(t('inference.rag.sources', { count: 1 }))
    expect(sources).toHaveTextContent('Borçlar Kanunu m.347')
    expect(findRawKeys(document.body)).toEqual([])
  })

  it('chat with documents: without an embedding session the reason is stated and it is prepared in one click', async () => {
    const key = chatKey('u1', SESSION_ID)
    useInferenceChatStore.setState({
      chats: {
        [key]: {
          system: '',
          draft: '',
          turns: [],
          maxTokens: null,
          temperature: 0.7,
          rag: {
            corpusId: 'corpus-1',
            indexId: 'index-1',
            mode: 'hybrid',
            topK: 5,
            rerank: false,
            rerankTopN: 30,
          },
          updatedAt: Date.now(),
        },
      },
    })
    const { calls } = routes(makeSession(), {
      '/v1/rag/corpora': page([]),
      '/v1/rag/corpora/corpus-1/indexes': [],
      '/v1/base-models': page([]),
      'POST /v1/rag/indexes/index-1/search': () =>
        apiError(409, 'rag_embedding_session_required', 'oturum yok', {
          index_model: 'BAAI/bge-m3',
          base_model_id: 'bm-bge',
          model_version_id: null,
        }),
      'POST /v1/inference/sessions': makeSession({
        id: 'emb-1',
        engine: 'pooling',
        status: 'queued',
      }),
    })
    mount()
    await userEvent.type(
      await screen.findByRole('textbox', { name: t('inference.playground.message') }),
      'Fesih nasıl yapılır?',
    )
    await userEvent.click(screen.getByRole('button', { name: t('inference.playground.send') }))
    expect(
      await screen.findByText(t('inference.rag.needEmbed', { model: 'BAAI/bge-m3' })),
    ).toBeInTheDocument()
    // The message was not sent: the draft stays, there is no chat request.
    expect(calls.some((c) => c.path.endsWith('/v1/chat/completions'))).toBe(false)

    await userEvent.click(screen.getByRole('button', { name: t('inference.rag.prepareEmbed') }))
    expect(await screen.findByText(t('inference.rag.preparing'))).toBeInTheDocument()
    const created = calls.find((c) => c.method === 'POST' && c.path === '/v1/inference/sessions')
    expect(created?.body).toMatchObject({
      project_id: PROJECT_ID,
      base_model_id: 'bm-bge',
      name: t('inference.rag.embedName'),
    })
    expect(findRawKeys(document.body)).toEqual([])
  })

  it('an embedding session shows a similarity check instead of chat; no measurement tabs', async () => {
    const pooled = makeSession({
      engine: 'pooling',
      served_model_name: 'bge-m3',
      source_json: {
        kind: 'base_model',
        label: 'bge-m3',
        pooling_mode: 'embed',
        hf_id: 'BAAI/bge-m3',
      },
    })
    const { calls } = routes(pooled, {
      [`POST /v1/inference/sessions/${SESSION_ID}/v1/embeddings`]: {
        data: [
          { index: 0, embedding: [1, 0, 0] },
          { index: 1, embedding: [0.6, 0.8, 0] },
        ],
      },
    })
    mount()
    expect(await screen.findByText(t('inference.pooling.embedTitle'))).toBeInTheDocument()
    expect(screen.queryByRole('tab', { name: t('inference.detail.tabs.probe') })).toBeNull()
    expect(screen.queryByRole('tab', { name: t('inference.detail.tabs.benchmark') })).toBeNull()
    expect(screen.queryByRole('button', { name: t('inference.detail.evaluate') })).toBeNull()

    await userEvent.type(
      screen.getByRole('textbox', { name: t('inference.pooling.embedFirst') }),
      'kira sözleşmesi',
    )
    await userEvent.type(
      screen.getByRole('textbox', { name: t('inference.pooling.embedSecond') }),
      'kiracının feshi',
    )
    await userEvent.click(screen.getByRole('button', { name: t('inference.pooling.embedRun') }))
    const result = await screen.findByTestId('pooling-result')
    expect(result).toHaveTextContent(t('inference.pooling.similarity', { value: '0.6000' }))
    expect(result).toHaveTextContent(t('inference.pooling.dimensions', { count: 3 }))
    const call = calls.find((c) => c.path.endsWith('/v1/embeddings'))
    expect(call?.body).toEqual({ input: ['kira sözleşmesi', 'kiracının feshi'] })

    // The API examples show the embedding endpoint.
    await userEvent.click(screen.getByRole('tab', { name: t('inference.detail.tabs.access') }))
    expect(screen.getAllByText(/\/embeddings/).length).toBeGreaterThan(0)
    expect(screen.getByText(t('inference.access.poolingLimits'))).toBeInTheDocument()
    expect(findRawKeys(document.body)).toEqual([])
  })

  it('a reranking session scores documents, the most relevant on top', async () => {
    const pooled = makeSession({
      engine: 'pooling',
      served_model_name: 'bge-reranker-v2-m3',
      source_json: { kind: 'base_model', label: 'bge-reranker-v2-m3', pooling_mode: 'rerank' },
    })
    routes(pooled, {
      [`POST /v1/inference/sessions/${SESSION_ID}/v1/rerank`]: {
        results: [
          { index: 1, relevance_score: 0.97 },
          { index: 0, relevance_score: 0.02 },
        ],
      },
    })
    mount()
    await userEvent.type(
      await screen.findByRole('textbox', { name: t('inference.pooling.rerankFirst') }),
      'Fesih nasıl yapılır?',
    )
    await userEvent.type(
      screen.getByRole('textbox', { name: t('inference.pooling.rerankSecond') }),
      'Tapu harcı{enter}Fesih yazılı yapılır',
    )
    await userEvent.click(screen.getByRole('button', { name: t('inference.pooling.rerankRun') }))
    const items = within(await screen.findByTestId('pooling-result')).getAllByRole('listitem')
    expect(items.map((item) => item.textContent)).toEqual([
      '0.9700 · Fesih yazılı yapılır',
      '0.0200 · Tapu harcı',
    ])
  })

  it('a session opened from a merged export states its weights', async () => {
    routes(
      makeSession({
        base_model_id: null,
        model_version_id: 'ver-3',
        source_json: {
          kind: 'model_version',
          label: 'soc v3',
          base_model_ref: 'Qwen/Qwen2.5-1.5B-Instruct',
          checkpoint_prefix: 'runs/r/checkpoints/step-254',
          weights: 'merged',
          merged_prefix: 'exports/ver-3/vllm-ready/exp-1/merged',
        },
      }),
    )
    mount()
    const value = await screen.findByText(t('inference.detail.weightKinds.merged'))
    expect(value).toHaveAttribute('title', 'exports/ver-3/vllm-ready/exp-1/merged')
    expect(screen.getByText(t('inference.detail.weights'))).toBeInTheDocument()
    expect(findRawKeys(document.body)).toEqual([])
  })

  it('the reason for the engine decision is written together with the measurement', async () => {
    routes(
      makeSession({
        engine: 'tensorrt-llm',
        provider_kind: 'local-docker',
        source_json: {
          kind: 'base_model',
          label: 'Qwen2.5 1.5B Instruct',
          base_model_ref: 'Qwen/Qwen2.5-1.5B-Instruct',
          engine_decision: {
            requested: 'auto',
            engine: 'tensorrt-llm',
            reason: 'measured',
            measured: {
              vllm: { concurrency: 8, tok_s: 493 },
              'tensorrt-llm': { concurrency: 8, tok_s: 540.4 },
            },
            compared_at: 8,
          },
        },
      }),
    )
    mount()
    expect(await screen.findByText(t('inference.engines.tensorrt-llm'))).toBeInTheDocument()
    expect(
      screen.getByText(
        t('inference.engineReasons.measured', { concurrency: 8, vllm: '493', trt: '540' }),
      ),
    ).toBeInTheDocument()
    expect(findRawKeys(document.body)).toEqual([])
  })

  it('API access gives the full base_url and the model; the key is not written on the page', async () => {
    routes(makeSession())
    mount()
    await userEvent.click(
      await screen.findByRole('tab', { name: t('inference.detail.tabs.access') }),
    )
    expect(
      screen.getAllByText(`${window.location.origin}/api/v1/inference/sessions/${SESSION_ID}/v1`)
        .length,
    ).toBeGreaterThan(0)
    expect(screen.getAllByText(/AKORT_API_TOKEN/).length).toBeGreaterThan(0)
    expect(document.body.textContent).not.toMatch(/Bearer ey|mtp_[a-z0-9]{8}/i)
  })

  it('capacity measurement levels in a table and a chart; errors separate', async () => {
    routes(makeSession())
    mount()
    await userEvent.click(
      await screen.findByRole('tab', { name: t('inference.detail.tabs.benchmark') }),
    )
    const result = await screen.findByTestId('benchmark-result')
    expect(within(result).getByText('74.6')).toBeInTheDocument()
    expect(within(result).getByText('1.84×')).toBeInTheDocument()
    expect(within(result).getByText('7/8')).toBeInTheDocument()
    expect(within(result).getByText(/HTTP 500: kapasite/)).toBeInTheDocument()
    expect(findRawKeys(document.body)).toEqual([])
  })

  it('failed session: summary in the UI language, can be deleted, cannot be stopped', async () => {
    routes(
      makeSession({
        status: 'failed',
        error_code: 'exited',
        error_message: 'Cikarim motoru hazir olmadan kapandi.',
        failure: {
          code: 'inference_exited',
          message: 'Cikarim motoru hazir olmadan kapandi.',
          detail: {},
          output: 'CUDA out of memory',
        },
      }),
    )
    mount()
    expect(await screen.findByText(t('jobFailure.inference_exited'))).toBeInTheDocument()
    expect(screen.getByText('CUDA out of memory')).toBeInTheDocument()
    expect(screen.getByRole('button', { name: t('inference.detail.delete') })).toBeInTheDocument()
    expect(screen.queryByRole('button', { name: t('inference.detail.stop') })).toBeNull()
  })

  it('a viewer cannot stop or evaluate', async () => {
    useAuthStore.setState({
      user: {
        id: 'v1',
        email: 'viewer@example.com',
        display_name: 'Viewer',
        is_active: true,
        last_login_at: null,
        roles: ['viewer'],
      },
      isReady: true,
    })
    routes(makeSession())
    mount()
    await screen.findByRole('tab', { name: t('inference.detail.tabs.playground') })
    expect(screen.queryByRole('button', { name: t('inference.detail.stop') })).toBeNull()
    expect(screen.queryByRole('button', { name: t('inference.detail.evaluate') })).toBeNull()
  })

  it('the stop request is sent', async () => {
    const { calls } = routes(makeSession(), {
      [`POST /v1/inference/sessions/${SESSION_ID}/stop`]: makeSession({ status: 'stopping' }),
    })
    mount()
    await userEvent.click(await screen.findByRole('button', { name: t('inference.detail.stop') }))
    await waitFor(() =>
      expect(calls.some((c) => c.method === 'POST' && c.path.endsWith('/stop'))).toBe(true),
    )
  })

  const reply = () =>
    sse([
      '{"choices":[{"delta":{"content":"Ankara"}}]}',
      '{"choices":[{"delta":{"content":"."},"finish_reason":"stop"}]}',
      '{"choices":[],"usage":{"prompt_tokens":12,"completion_tokens":3}}',
      '[DONE]',
    ])
  const ask = async (text: string) => {
    const box = await screen.findByRole('textbox', { name: t('inference.playground.message') })
    await userEvent.clear(box)
    await userEvent.type(box, text)
    await userEvent.click(screen.getByRole('button', { name: t('inference.playground.send') }))
  }

  it('the chat is not lost when the tab changes and when coming back to the session', async () => {
    // Found in a live test: switching tabs or coming back from the list wiped the
    // history completely (it was only inside the component).
    routes(makeSession(), {
      [`POST /v1/inference/sessions/${SESSION_ID}/v1/chat/completions`]: reply,
    })
    const first = mount()
    await ask('Başkent neresi?')
    expect(await screen.findByText('Ankara.')).toBeInTheDocument()
    // Context indicator: prompt + generated = 15; the session's context is 2048.
    expect(screen.getByTestId('context-used')).toHaveTextContent(
      t('inference.playground.context', { used: formatNumber(15), max: formatNumber(2048) }),
    )

    await userEvent.click(screen.getByRole('tab', { name: t('inference.detail.tabs.access') }))
    await userEvent.click(screen.getByRole('tab', { name: t('inference.detail.tabs.playground') }))
    expect(screen.getByText('Ankara.')).toBeInTheDocument()
    expect(screen.getByText('Başkent neresi?')).toBeInTheDocument()

    // Rejoining the session: the page is closed and reopened.
    first.unmount()
    mount()
    expect(await screen.findByText('Ankara.')).toBeInTheDocument()
    // Kept in tab storage under a user-specific key.
    expect(sessionStorage.getItem('akort.inference-chat')).toContain(chatKey('u1', SESSION_ID))
  })

  it("in the same tab another user does not see the previous person's chat", async () => {
    useInferenceChatStore.getState().update(chatKey('u1', SESSION_ID), {
      turns: [
        { role: 'user', content: 'gizli soru' },
        { role: 'assistant', content: 'gizli yanit' },
      ],
    })
    useAuthStore.setState({
      user: {
        id: 'u2',
        email: 'baska@example.com',
        display_name: 'Baska',
        is_active: true,
        last_login_at: null,
        roles: ['researcher'],
      },
      isReady: true,
    })
    routes(makeSession())
    mount()
    expect(await screen.findByText(t('inference.playground.empty'))).toBeInTheDocument()
    expect(screen.queryByText('gizli yanit')).toBeNull()
  })

  it('a rejected message leaves the history and goes back to the box; the next request does not carry it', async () => {
    // Found in a live test: a message over the context stayed in the history, and every
    // later short message went along with it and silently got an empty response.
    let rejected = true
    const { calls } = routes(makeSession(), {
      [`POST /v1/inference/sessions/${SESSION_ID}/v1/chat/completions`]: () =>
        rejected
          ? new Response(
              JSON.stringify({
                error: {
                  message: 'Prompt (5000) + max_tokens (512) exceeds the maximum length (2048).',
                },
              }),
              { status: 400, headers: { 'content-type': 'application/json' } },
            )
          : reply(),
    })
    mount()
    await ask('çok uzun mesaj')
    expect(await screen.findByText(/exceeds the maximum length \(2048\)/)).toBeInTheDocument()
    expect(screen.getByText(t('inference.playground.overflowHint'))).toBeInTheDocument()
    const box = screen.getByRole('textbox', { name: t('inference.playground.message') })
    expect(box).toHaveValue('çok uzun mesaj')
    expect(screen.queryByText(t('inference.playground.you'))).toBeNull()

    rejected = false
    await ask('Merhaba')
    expect(await screen.findByText('Ankara.')).toBeInTheDocument()
    const chats = calls.filter((c) => c.path.endsWith('/v1/chat/completions'))
    expect(chats.at(-1)?.body).toMatchObject({ messages: [{ role: 'user', content: 'Merhaba' }] })
  })

  it('warns when the context is about to fill up', async () => {
    useInferenceChatStore.getState().update(chatKey('u1', SESSION_ID), {
      turns: [
        { role: 'user', content: 'uzun konusma' },
        {
          role: 'assistant',
          content: 'uzun yanit',
          stats: {
            text: 'uzun yanit',
            reasoning: '',
            usage: { prompt_tokens: 1700, completion_tokens: 100 },
            ttftMs: 10,
            totalMs: 20,
            finishReason: 'stop',
          },
        },
      ],
    })
    routes(makeSession())
    mount()
    expect(await screen.findByText(t('inference.playground.contextNearFull'))).toBeInTheDocument()
  })

  it('a deleted session is not fetched again before the page closes (no 404)', async () => {
    // Found in a live browser test: the delete success notice redraws the page
    // once more before navigating away; in that render the released queries
    // fetched the details and the log again, and two 404s hit the console.
    const session = makeSession({ status: 'stopped' })
    const { calls } = routes(session, {
      [`DELETE /v1/inference/sessions/${SESSION_ID}`]: { message: 'silindi' },
    })
    function Harness() {
      const query = useInferenceSession(SESSION_ID)
      useInferenceLogs(SESSION_ID, false)
      const remove = useDeleteInferenceSession()
      return (
        <div>
          <p>{query.data?.name ?? 'yok'}</p>
          <button
            type="button"
            onClick={() => remove.mutate({ id: SESSION_ID, confirm_name: session.name })}
          >
            sil
          </button>
          {remove.isSuccess && <p>silindi</p>}
        </div>
      )
    }
    useInferenceChatStore.getState().update(chatKey('u1', SESSION_ID), {
      turns: [{ role: 'user', content: 'silinecek' }],
    })
    const { client, unmount } = renderWithProviders(<Harness />)
    expect(await screen.findByText('qwen deneme')).toBeInTheDocument()
    await waitFor(() => expect(calls.some((c) => c.path.endsWith('/logs'))).toBe(true))
    await userEvent.click(screen.getByRole('button', { name: 'sil' }))

    // The chat of the deleted session stored in the tab goes too.
    expect(useInferenceChatStore.getState().chats[chatKey('u1', SESSION_ID)]).toBeUndefined()
    // In the render after success the session is still on screen; it was not refetched.
    expect(await screen.findByText('silindi')).toBeInTheDocument()
    expect(screen.getByText('qwen deneme')).toBeInTheDocument()
    const deletedAt = calls.findIndex((c) => c.method === 'DELETE')
    expect(calls.slice(deletedAt + 1).filter((c) => c.path.includes(SESSION_ID))).toEqual([])
    // When the page closes, the session's queries are released.
    unmount()
    expect(
      client.getQueryCache().findAll({ queryKey: ['inference', 'session', SESSION_ID] }),
    ).toEqual([])
  })
})

describe('Inference list', () => {
  beforeEach(() => {
    signInAsResearcher()
    useUiStore.setState({ activeProjectId: PROJECT_ID })
  })
  afterEach(() => vi.unstubAllGlobals())

  it('states the reason on the demo provider and locks new sessions', async () => {
    stubApi({
      '/v1/inference/options': {
        supported: false,
        engine: null,
        reason: 'Demo',
        unified_memory: false,
        memory_fraction_cap: 0.9,
        resident_fraction: 0,
        default_ttl_minutes: 120,
        max_ttl_minutes: 1440,
        presets: [],
        servable_tasks: [],
        min_job_fraction: 0.15,
      },
      '/v1/inference/sessions': page([makeSession()]),
    })
    renderWithProviders(<InferencePage />)
    expect(await screen.findByText(t('inference.unsupported'))).toBeInTheDocument()
    expect(screen.getByRole('button', { name: t('inference.newSession') })).toBeDisabled()
    expect(await screen.findByText('qwen deneme')).toBeInTheDocument()
    expect(screen.getByText(t('inference.statuses.ready'))).toBeInTheDocument()
    expect(findRawKeys(document.body)).toEqual([])
  })
})

const MAC_OPTIONS = {
  supported: true,
  engine: 'transformers',
  reason: null,
  unified_memory: true,
  memory_fraction_cap: 0.5,
  resident_fraction: 0,
  default_ttl_minutes: 120,
  max_ttl_minutes: 1440,
  presets: [],
  servable_tasks: ['llm-sft'],
  min_job_fraction: 0.15,
}

function capacity(host: Record<string, unknown> | null) {
  return {
    engine: 'transformers',
    unified_memory: true,
    counts: { queued: 1, starting: 0, ready: 1, stopping: 0 },
    sessions: [],
    estimated_mb: 6553,
    reserved_fraction: 0,
    fraction_cap: 0.5,
    host,
  }
}

describe('Session preparation: queue, re-prepare, capacity', () => {
  beforeEach(() => {
    signInAsResearcher()
    useUiStore.setState({ activeProjectId: PROJECT_ID })
  })
  afterEach(() => vi.unstubAllGlobals())

  it("states a queued session's position and the training running ahead of it", async () => {
    // Live: a session opened after training stayed "queued" for 20 min without saying why.
    stubApi({
      '/v1/inference/options': MAC_OPTIONS,
      '/v1/inference/capacity': capacity(null),
      '/v1/inference/sessions': page([
        makeSession({
          status: 'queued',
          queue: {
            position: 2,
            ahead: 1,
            running: [{ kind: 'training', label: 'hukuk veri seti egitim' }],
          },
        }),
      ]),
    })
    renderWithProviders(<InferencePage />)
    const note = await screen.findByTestId('session-queue')
    expect(note).toHaveTextContent(t('inference.queue.position', { position: 2 }))
    expect(note).toHaveTextContent('hukuk veri seti egitim')
    expect(note).toHaveTextContent(t('inference.queue.kinds.training'))
    expect(findRawKeys(document.body)).toEqual([])
  })

  it('a stopped session is prepared again from the list with the same settings; the list stays open', async () => {
    const { calls } = stubApi({
      '/v1/inference/options': MAC_OPTIONS,
      '/v1/inference/capacity': capacity(null),
      '/v1/inference/sessions': page([
        makeSession({ status: 'stopped' }),
        makeSession({ id: 'sess-2', name: 'acik', status: 'ready' }),
      ]),
      [`POST /v1/inference/sessions/${SESSION_ID}/relaunch`]: makeSession({
        id: 'sess-3',
        status: 'queued',
      }),
    })
    renderWithProviders(
      <Routes>
        <Route path="/" element={<InferencePage />} />
        <Route path="/app/inference/:sessionId" element={<p>oturum sayfasi</p>} />
      </Routes>,
      { route: '/' },
    )
    const buttons = await screen.findAllByRole('button', { name: t('inference.relaunch') })
    expect(buttons).toHaveLength(1) // only on the stopped session
    await userEvent.click(buttons[0])
    await waitFor(() =>
      expect(
        calls.some(
          (c) => c.method === 'POST' && c.path === `/v1/inference/sessions/${SESSION_ID}/relaunch`,
        ),
      ).toBe(true),
    )
    expect(screen.queryByText('oturum sayfasi')).toBeNull()
  })

  it('the Mac capacity panel shows the measured free memory, swap and the warning', async () => {
    stubApi({
      '/v1/inference/options': MAC_OPTIONS,
      '/v1/inference/capacity': capacity({
        hostname: 'MacBook-Pro',
        total_mb: 49152,
        available_mb: 9000,
        swap_used_mb: 18480,
        reserve_mb: 4915,
        measured_at: '2026-10-04T00:10:00Z',
      }),
      '/v1/inference/sessions': page([makeSession()]),
    })
    renderWithProviders(<InferencePage />)
    const panel = await screen.findByTestId('inference-capacity')
    // Values with their unit (GiB): it used to compute MiB/1024 and label it "GB".
    expect(panel).toHaveTextContent(formatVram(6553)) // estimated session memory
    expect(panel).toHaveTextContent(formatVram(9000)) // measured free memory
    expect(panel).toHaveTextContent(formatVram(49152)) // total
    expect(
      within(panel).getByText(t('inference.capacity.swapping', { swap: formatVram(18480) })),
    ).toBeInTheDocument()
  })

  it('without a measurement it says no check was made', async () => {
    stubApi({
      '/v1/inference/options': MAC_OPTIONS,
      '/v1/inference/capacity': capacity(null),
      '/v1/inference/sessions': page([]),
    })
    renderWithProviders(<InferencePage />)
    expect(await screen.findByText(t('inference.capacity.notMeasured'))).toBeInTheDocument()
  })
})

describe('Session page: re-prepare', () => {
  beforeEach(() => {
    signInAsResearcher()
    useUiStore.setState({ activeProjectId: PROJECT_ID })
    useInferenceChatStore.setState({ chats: {} })
  })
  afterEach(() => vi.unstubAllGlobals())

  it('a stopped session is prepared again with the same settings and it goes to the new session', async () => {
    const { calls } = routes(
      makeSession({ status: 'stopped', stopped_at: '2026-10-01T12:00:00Z' }),
      {
        [`POST /v1/inference/sessions/${SESSION_ID}/relaunch`]: makeSession({
          id: 'sess-3',
          status: 'queued',
        }),
        '/v1/inference/sessions/sess-3': makeSession({
          id: 'sess-3',
          name: 'yeni kopya',
          status: 'queued',
        }),
        '/v1/inference/sessions/sess-3/logs': {
          session_id: 'sess-3',
          status: 'queued',
          log_tail: '',
        },
      },
    )
    mount()
    await userEvent.click(await screen.findByRole('button', { name: t('inference.relaunch') }))
    await waitFor(() =>
      expect(calls.some((c) => c.path === `/v1/inference/sessions/${SESSION_ID}/relaunch`)).toBe(
        true,
      ),
    )
    expect(await screen.findByText('yeni kopya')).toBeInTheDocument()
  })

  it("a queued session's page also says what it is waiting for", async () => {
    routes(
      makeSession({
        status: 'queued',
        queue: { position: 1, ahead: 0, running: [{ kind: 'session_start', label: 'diger' }] },
      }),
    )
    mount()
    const note = await screen.findByTestId('session-queue')
    expect(note).toHaveTextContent(t('inference.queue.position', { position: 1 }))
    expect(note).toHaveTextContent('diger')
  })
})

function probeRun(overrides: Record<string, unknown> = {}) {
  return {
    id: 'probe-1',
    project_id: PROJECT_ID,
    session_id: SESSION_ID,
    session_snapshot_json: { source: { kind: 'model_version', label: 'hukuk v1' } },
    probe_set_version: '2026-10-04.1',
    status: 'completed',
    probe_count: 12,
    results_json: [
      {
        key: 'lang-en-system',
        category: 'language',
        placement: 'system',
        instruction: 'Answer only in English.',
        question: 'Su kaç derecede kaynar?',
        answer: 'Su 100 derecede kaynar.',
        passed: false,
        reason: 'expected language english, found turkish',
      },
      {
        key: 'lang-en-user',
        category: 'language',
        placement: 'user',
        instruction: 'Answer in English.',
        question: 'Su kaç derecede kaynar?',
        answer: 'Water boils at 100 degrees.',
        passed: true,
        reason: 'language: english',
      },
    ],
    summary_json: {
      passed: 1,
      total: 2,
      rate: 0.5,
      failed_requests: 0,
      by_category: { language: { passed: 1, total: 2 } },
      by_placement: { system: { passed: 0, total: 1 }, user: { passed: 1, total: 1 } },
    },
    error_message: null,
    started_at: null,
    finished_at: null,
    created_at: '2026-10-04T01:00:00Z',
    ...overrides,
  }
}

describe('Session page: instruction-following probe', () => {
  beforeEach(() => {
    signInAsResearcher()
    useUiStore.setState({ activeProjectId: PROJECT_ID })
    useInferenceChatStore.setState({ chats: {} })
  })
  afterEach(() => vi.unstubAllGlobals())

  it('the probe starts; the result is shown broken down by category and position, each answer with its reason', async () => {
    const { calls } = routes(makeSession(), {
      '/v1/inference/instruction-probes': [
        probeRun(),
        probeRun({
          id: 'probe-0',
          session_id: 'sess-baska',
          session_snapshot_json: { source: { kind: 'base_model', label: 'Qwen2.5 1.5B' } },
          summary_json: { passed: 2, total: 2, by_category: { language: { passed: 2, total: 2 } } },
        }),
      ],
      [`POST /v1/inference/sessions/${SESSION_ID}/instruction-probes`]: probeRun({
        status: 'queued',
        results_json: [],
        summary_json: {},
      }),
    })
    mount()
    await userEvent.click(
      await screen.findByRole('tab', { name: t('inference.detail.tabs.probe') }),
    )
    expect(await screen.findByTestId('probe-summary')).toHaveTextContent(
      t('inference.probe.summary', { passed: 1, total: 2, system: '0/1', user: '1/1' }),
    )
    expect(screen.getByText('expected language english, found turkish')).toBeInTheDocument()
    expect(screen.getAllByText(t('inference.probe.failed')).length).toBeGreaterThan(0)
    // Same set on two sessions: the comparison table shows the base and fine-tuned side by side.
    expect(screen.getByText(t('inference.probe.compareTitle'))).toBeInTheDocument()
    expect(screen.getByText('Qwen2.5 1.5B')).toBeInTheDocument()

    await userEvent.click(screen.getByRole('button', { name: t('inference.probe.start') }))
    await waitFor(() =>
      expect(calls.some((c) => c.method === 'POST' && c.path.endsWith('/instruction-probes'))).toBe(
        true,
      ),
    )
    expect(findRawKeys(document.body)).toEqual([])
  })
})

describe('Session page: header actions, engine and access tabs', () => {
  beforeEach(() => {
    signInAsResearcher()
    useUiStore.setState({ activeProjectId: PROJECT_ID })
    useInferenceChatStore.setState({ chats: {} })
    useToastStore.setState({ toasts: [] })
  })
  afterEach(() => {
    vi.unstubAllGlobals()
    Object.defineProperty(navigator, 'clipboard', { value: undefined, configurable: true })
  })

  it('the engine tab writes the settings and logs; the back button returns to the list', async () => {
    routes(makeSession())
    mount()
    await userEvent.click(
      await screen.findByRole('tab', { name: t('inference.detail.tabs.engine') }),
    )
    const config = (key: string) => screen.getByText(key).closest('div')!
    expect(config('max_model_len')).toHaveTextContent('2048')
    // A boolean as text, an empty value as a dash.
    expect(config('enable_prefix_caching')).toHaveTextContent('true')
    expect(config('async_scheduling')).toHaveTextContent('false')
    expect(config('attention_backend')).toHaveTextContent('—')
    expect(await screen.findByText('[serve] Listening: 127.0.0.1:41234')).toBeInTheDocument()

    await userEvent.click(screen.getByRole('button', { name: t('inference.detail.back') }))
    expect(await screen.findByText('liste')).toBeInTheDocument()
  })

  it('the report is downloaded as a zip; if it cannot be downloaded the reason is reported', async () => {
    let fail = false
    const { calls } = routes(makeSession(), {
      [`/v1/inference/sessions/${SESSION_ID}/report`]: () =>
        fail ? apiError(409, 'report_not_ready', 'Rapor henuz hazir degil.') : { ok: true },
    })
    Object.defineProperty(URL, 'createObjectURL', {
      value: vi.fn(() => 'blob:report'),
      configurable: true,
    })
    Object.defineProperty(URL, 'revokeObjectURL', { value: vi.fn(), configurable: true })
    const click = vi.spyOn(HTMLAnchorElement.prototype, 'click').mockImplementation(() => {})
    mount()
    const report = await screen.findByRole('button', { name: t('inference.detail.report') })
    await userEvent.click(report)
    await waitFor(() => expect(click).toHaveBeenCalledTimes(1))
    const anchor = click.mock.contexts[0] as HTMLAnchorElement
    expect(anchor.download).toBe('inference-qwen2-5-0-5b-instruct-sess-1.zip')
    expect(anchor.href).toBe('blob:report')
    expect(calls.some((c) => c.path === `/v1/inference/sessions/${SESSION_ID}/report`)).toBe(true)

    fail = true
    await userEvent.click(report)
    await waitFor(() =>
      expect(useToastStore.getState().toasts.at(-1)).toMatchObject({
        tone: 'danger',
        title: 'Rapor henuz hazir degil.',
      }),
    )
    expect(click).toHaveBeenCalledTimes(1)
    click.mockRestore()
  })

  it('the evaluate button opens the dialog targeting the session; cancel closes it', async () => {
    routes(makeSession())
    mount()
    await userEvent.click(
      await screen.findByRole('button', { name: t('inference.detail.evaluate') }),
    )
    const dialog = await screen.findByRole('dialog', { name: t('evaluations.run') })
    expect(within(dialog).getByText('qwen deneme · Qwen2.5 0.5B Instruct')).toBeInTheDocument()
    expect(within(dialog).getByText(t('flows.evaluate.sessionHint'))).toBeInTheDocument()
    await userEvent.click(within(dialog).getByRole('button', { name: t('app.cancel') }))
    expect(screen.queryByRole('dialog')).toBeNull()
  })

  it('a finished session is deleted by confirming its name: cancel sends no request, a rejection is reported', async () => {
    let refuse = true
    const { calls } = routes(makeSession({ status: 'stopped' }), {
      [`DELETE /v1/inference/sessions/${SESSION_ID}`]: () =>
        refuse
          ? apiError(409, 'session_has_running_eval', 'Oturuma karsi kosan bir degerlendirme var.')
          : { message: 'silindi' },
    })
    mount()
    const remove = await screen.findByRole('button', { name: t('inference.detail.delete') })
    await userEvent.click(remove)
    let dialog = await screen.findByRole('dialog', { name: t('inference.detail.deleteTitle') })
    await userEvent.click(within(dialog).getByRole('button', { name: t('app.cancel') }))
    expect(screen.queryByRole('dialog')).toBeNull()
    expect(calls.some((c) => c.method === 'DELETE')).toBe(false)

    const confirm = async () => {
      await userEvent.click(remove)
      dialog = await screen.findByRole('dialog', { name: t('inference.detail.deleteTitle') })
      await userEvent.type(within(dialog).getAllByRole('textbox')[0]!, 'qwen deneme')
      await userEvent.click(within(dialog).getByRole('button', { name: t('app.confirm') }))
    }
    await confirm()
    await waitFor(() =>
      expect(useToastStore.getState().toasts.at(-1)).toMatchObject({
        tone: 'danger',
        title: 'Oturuma karsi kosan bir degerlendirme var.',
      }),
    )
    expect(calls.find((c) => c.method === 'DELETE')?.body).toEqual({ confirm_name: 'qwen deneme' })

    refuse = false
    await userEvent.click(within(dialog).getByRole('button', { name: t('app.confirm') }))
    expect(await screen.findByText('liste')).toBeInTheDocument()
    expect(useToastStore.getState().toasts.at(-1)).toMatchObject({
      tone: 'ok',
      title: t('inference.detail.deleted'),
    })
  })

  it("if stopping is rejected the server's reason is reported", async () => {
    routes(makeSession(), {
      [`POST /v1/inference/sessions/${SESSION_ID}/stop`]: apiError(
        409,
        'session_benchmark_running',
        'Kapasite olcumu bitmeden oturum durdurulamaz.',
      ),
    })
    mount()
    await userEvent.click(await screen.findByRole('button', { name: t('inference.detail.stop') }))
    await waitFor(() =>
      expect(useToastStore.getState().toasts.at(-1)).toMatchObject({
        tone: 'danger',
        title: 'Kapasite olcumu bitmeden oturum durdurulamaz.',
      }),
    )
  })

  it('access details are copied; if copying fails it says to select them by hand', async () => {
    const writeText = vi.fn<(text: string) => Promise<void>>(async () => undefined)
    Object.defineProperty(navigator, 'clipboard', { value: { writeText }, configurable: true })
    routes(makeSession())
    mount()
    await userEvent.click(
      await screen.findByRole('tab', { name: t('inference.detail.tabs.access') }),
    )
    const copies = screen.getAllByRole('button', { name: t('inference.access.copy') })
    expect(copies).toHaveLength(4)
    await userEvent.click(copies[0]!)
    expect(writeText).toHaveBeenCalledWith(
      `${window.location.origin}/api/v1/inference/sessions/${SESSION_ID}/v1`,
    )
    expect(useToastStore.getState().toasts.at(-1)).toMatchObject({
      tone: 'ok',
      title: t('inference.access.copied'),
    })
    await userEvent.click(copies[1]!)
    expect(writeText).toHaveBeenLastCalledWith('qwen2-5-0-5b-instruct')

    Object.defineProperty(navigator, 'clipboard', { value: undefined, configurable: true })
    Object.defineProperty(document, 'execCommand', { value: () => false, configurable: true })
    await userEvent.click(copies[2]!)
    expect(useToastStore.getState().toasts.at(-1)).toMatchObject({
      tone: 'warn',
      title: t('inference.access.copyFailed'),
    })
  })

  it("with several GPU cards the session's card and how it was chosen are written", async () => {
    const card = (index: number, name: string) => ({
      index,
      name,
      memory_total_mb: 24_564,
      unified_memory: false,
      uuid: null,
      compute_capability: null,
      memory_used_mb: null,
      utilization_percent: null,
      temperature_c: null,
      power_watts: null,
    })
    routes(makeSession({ device_index: 1, requested_device_index: null }), {
      '/v1/infrastructure/devices': {
        node: 'gpu-1',
        multi_gpu: true,
        devices: [card(0, 'NVIDIA GeForce RTX 4090'), card(1, 'NVIDIA GeForce RTX 3060')],
      },
    })
    mount()
    expect(
      await screen.findByText(
        `${t('gpuDevices.card', { index: 1 })} · NVIDIA GeForce RTX 3060 (${t('gpuDevices.autoShort')})`,
      ),
    ).toBeInTheDocument()
  })
})

describe('Session page: chat settings and stopping', () => {
  const CORPUS: RagCorpus = {
    id: 'corpus-1',
    project_id: PROJECT_ID,
    name: 'hukuk-korpusu',
    description: null,
    source_dataset_version_id: null,
    text_field: 'text',
    chunk_size: 512,
    chunk_overlap: 64,
    chunk_count: 2,
    created_at: '2026-10-03T10:00:00Z',
  }
  const INDEX: RagIndex = {
    id: 'index-1',
    corpus_id: CORPUS.id,
    label: 'bge-m3',
    model_ref: 'BAAI/bge-m3',
    dimensions: 1024,
    normalized: true,
    status: 'ready',
    embedded_count: 2,
    error_message: null,
    started_at: null,
    finished_at: null,
  }
  const FOUND: RagSearchResult = {
    hits: [],
    prompt: { system: 'Parcalara dayan.', user: 'Soru: Fesih?' },
    retrieval_mode: 'hybrid',
    reranked: true,
    embedding_session_id: 'emb-1',
    rerank_session_id: 'rr-1',
    index_id: INDEX.id,
    corpus_id: CORPUS.id,
    latency_ms: 30,
  }

  beforeEach(() => {
    signInAsResearcher()
    useUiStore.setState({ activeProjectId: PROJECT_ID })
    useInferenceChatStore.setState({ chats: {} })
    sessionStorage.clear()
  })
  afterEach(() => vi.unstubAllGlobals())

  it('mode, chunk count and reranking go to the search; length and temperature go to the chat', async () => {
    const { calls } = routes(makeSession(), {
      '/v1/rag/corpora': page([CORPUS]),
      [`/v1/rag/corpora/${CORPUS.id}/indexes`]: [INDEX],
      'POST /v1/rag/indexes/index-1/search': FOUND,
      [`POST /v1/inference/sessions/${SESSION_ID}/v1/chat/completions`]: () =>
        sse(['{"choices":[{"delta":{"content":"Yazili."},"finish_reason":"stop"}]}', '[DONE]']),
    })
    mount()
    await userEvent.click(await screen.findByRole('button', { name: t('inference.rag.corpus') }))
    await userEvent.click(await screen.findByRole('option', { name: 'hukuk-korpusu' }))
    await userEvent.click(await screen.findByRole('button', { name: t('inference.rag.index') }))
    await userEvent.click(await screen.findByRole('option', { name: /bge-m3 · BAAI\/bge-m3/ }))
    await userEvent.click(screen.getByRole('button', { name: t('inference.rag.mode') }))
    await userEvent.click(
      await screen.findByRole('option', { name: t('inference.rag.modes.hybrid') }),
    )
    fireEvent.change(screen.getByRole('spinbutton', { name: t('inference.rag.topK') }), {
      target: { value: '3' },
    })
    // The candidate count is asked only while reranking is on.
    expect(screen.queryByRole('spinbutton', { name: t('inference.rag.rerankTopN') })).toBeNull()
    await userEvent.click(
      screen.getByRole('switch', { name: new RegExp(`^${t('inference.rag.rerank')}`) }),
    )
    fireEvent.change(screen.getByRole('spinbutton', { name: t('inference.rag.rerankTopN') }), {
      target: { value: '20' },
    })
    fireEvent.change(
      screen.getByRole('spinbutton', { name: t('inference.playground.maxTokens') }),
      { target: { value: '256' } },
    )
    fireEvent.change(
      screen.getByRole('spinbutton', { name: t('inference.playground.temperature') }),
      { target: { value: '0.2' } },
    )
    await userEvent.type(
      screen.getByRole('textbox', { name: t('inference.playground.message') }),
      'Fesih?',
    )
    await userEvent.click(screen.getByRole('button', { name: t('inference.playground.send') }))
    expect(await screen.findByText('Yazili.')).toBeInTheDocument()
    expect(calls.find((c) => c.path === '/v1/rag/indexes/index-1/search')?.body).toEqual({
      query: 'Fesih?',
      top_k: 3,
      retrieval_mode: 'hybrid',
      rerank: true,
      rerank_top_n: 20,
    })
    expect(calls.find((c) => c.path.endsWith('/v1/chat/completions'))?.body).toMatchObject({
      max_tokens: 256,
      temperature: 0.2,
    })
  })

  it('without a reranking session it is prepared with the preferred reranker; a rejection is reported', async () => {
    useInferenceChatStore.setState({
      chats: {
        [chatKey('u1', SESSION_ID)]: {
          system: '',
          draft: '',
          turns: [],
          maxTokens: null,
          temperature: 0.7,
          rag: {
            corpusId: CORPUS.id,
            indexId: INDEX.id,
            mode: 'hybrid',
            topK: 5,
            rerank: true,
            rerankTopN: 30,
          },
          updatedAt: Date.now(),
        },
      },
    })
    let refuse = true
    const { calls } = routes(makeSession(), {
      '/v1/rag/corpora': page([CORPUS]),
      [`/v1/rag/corpora/${CORPUS.id}/indexes`]: [INDEX],
      '/v1/base-models': page([
        { id: 'bm-rr-x', hf_id: 'x/baska-reranker', task_types: ['reranking'] },
        { id: 'bm-rr', hf_id: 'BAAI/bge-reranker-v2-m3', task_types: ['reranking'] },
        { id: 'bm-llm', hf_id: 'Qwen/Qwen2.5', task_types: ['llm-sft'] },
      ]),
      'POST /v1/rag/indexes/index-1/search': apiError(
        409,
        'rag_rerank_session_required',
        'yeniden siralama oturumu yok',
      ),
      'POST /v1/inference/sessions': () =>
        refuse
          ? apiError(409, 'session_memory_full', 'Bellek dolu: once bir oturumu durdurun.')
          : makeSession({ id: 'rr-1', engine: 'pooling', status: 'queued' }),
    })
    mount()
    await userEvent.type(
      await screen.findByRole('textbox', { name: t('inference.playground.message') }),
      'Fesih?',
    )
    await userEvent.click(screen.getByRole('button', { name: t('inference.playground.send') }))
    expect(await screen.findByText(t('inference.rag.needRerank'))).toBeInTheDocument()
    const prepare = screen.getByRole('button', { name: t('inference.rag.prepareRerank') })
    await userEvent.click(prepare)
    expect(await screen.findByText('Bellek dolu: once bir oturumu durdurun.')).toBeInTheDocument()
    refuse = false
    await userEvent.click(prepare)
    expect(await screen.findByText(t('inference.rag.preparing'))).toBeInTheDocument()
    const created = calls.filter((c) => c.method === 'POST' && c.path === '/v1/inference/sessions')
    expect(created).toHaveLength(2)
    expect(created[1]!.body).toEqual({
      project_id: PROJECT_ID,
      name: t('inference.rag.rerankName'),
      base_model_id: 'bm-rr',
    })
    expect(calls.some((c) => c.path.endsWith('/v1/chat/completions'))).toBe(false)
  })

  it('when the stream is stopped the partial answer stays in the history as "stopped"', async () => {
    routes(makeSession())
    const inner = globalThis.fetch
    vi.stubGlobal('fetch', async (input: RequestInfo | URL, init?: RequestInit) => {
      if (!String(input).includes('/chat/completions')) return inner(input, init)
      const encoder = new TextEncoder()
      const body = new ReadableStream<Uint8Array>({
        start(controller) {
          controller.enqueue(
            encoder.encode('data: {"choices":[{"delta":{"content":"Yarim cev"}}]}\n\n'),
          )
          // Like a real fetch: on abort, reading the body ends with an error.
          init?.signal?.addEventListener('abort', () =>
            controller.error(new DOMException('Aborted', 'AbortError')),
          )
        },
      })
      return new Response(body, { status: 200, headers: { 'content-type': 'text/event-stream' } })
    })
    mount()
    const box = await screen.findByRole('textbox', { name: t('inference.playground.message') })
    await userEvent.type(box, 'Uzun anlat')
    await userEvent.click(screen.getByRole('button', { name: t('inference.playground.send') }))
    expect(await screen.findByText('Yarim cev')).toBeInTheDocument()
    // The button next to the input area (not the header button that stops the session).
    const composer = box.parentElement!
    await userEvent.click(
      within(composer).getByRole('button', { name: t('inference.playground.stop') }),
    )
    expect(await screen.findByText(t('inference.playground.cancelled'))).toBeInTheDocument()
    expect(screen.getByText('Yarim cev')).toBeInTheDocument()
    expect(
      within(composer).getByRole('button', { name: t('inference.playground.send') }),
    ).toBeInTheDocument()
    const turns = useInferenceChatStore.getState().chats[chatKey('u1', SESSION_ID)]?.turns ?? []
    expect(turns.at(-1)).toMatchObject({ role: 'assistant', content: 'Yarim cev', cancelled: true })
  })
})
