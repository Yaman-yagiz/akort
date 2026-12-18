import { fireEvent, screen, waitFor, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import RagPage from './RagPage'
import { useToastStore } from '@/components/ui/feedback'
import i18n from '@/i18n'
import { renderWithProviders } from '@/test/utils'
import {
  apiError,
  signInAsMaintainer,
  signInAsResearcher,
  stubApi,
  type RecordedCall,
} from '@/components/domain/lifecycle.testing'
import { useAuthStore } from '@/store/auth'
import { useUiStore } from '@/store/ui'

const t = (key: string, options?: Record<string, unknown>) => i18n.t(key, options)

const PROJECT_ID = '11111111-1111-1111-1111-111111111111'
const CORPUS_ID = '22222222-2222-2222-2222-222222222222'
const INDEX_ID = '33333333-3333-3333-3333-333333333333'
const QUERY_SET_ID = '44444444-4444-4444-4444-444444444444'
const DATASET_ID = '55555555-5555-5555-5555-555555555555'
const VERSION_ID = '66666666-6666-6666-6666-666666666666'

const CORPUS = {
  id: CORPUS_ID,
  project_id: PROJECT_ID,
  name: 'dolly-tr',
  chunk_count: 994,
  chunk_size: 512,
  chunk_overlap: 64,
  created_at: '2026-09-25T10:00:00Z',
}

const INDEX = {
  id: INDEX_ID,
  corpus_id: CORPUS_ID,
  label: 'e5-small',
  model_ref: 'intfloat/multilingual-e5-small',
  dimensions: 384,
  normalized: true,
  status: 'ready',
  embedded_count: 994,
  error_message: null,
  started_at: null,
  finished_at: null,
  embedding_info: {
    prefix_policy: 'e5',
    passage_prefix: 'passage: ',
    query_prefix: 'query: ',
    max_seq_length: 512,
    chunk_count: 994,
    truncated_chunk_count: 12,
    truncated_ratio: 0.0121,
    token_count_max: 700,
    seen_fraction_mean: 0.98,
  },
}

function evaluation(
  id: string,
  topK: number,
  results: Record<string, number>,
  status = 'completed',
) {
  return {
    id,
    index_id: INDEX_ID,
    query_set_id: QUERY_SET_ID,
    top_k: topK,
    retrieval_mode: 'vector',
    rerank_top_n: null,
    reranker_model_ref: null,
    status,
    results_json: results,
    error_message: null,
    started_at: null,
    finished_at: null,
    created_at: '2026-09-25T10:00:00Z',
  }
}

// top_k=5: only k <= 5 is measured (BUG-rag-6); there is NO @10 key.
const TOP5 = evaluation('77777777-7777-7777-7777-777777777777', 5, {
  'recall@1': 0.4,
  'recall@3': 0.6,
  'recall@5': 0.8,
  'ndcg@5': 0.7,
  'mrr@5': 0.55,
})
const TOP10 = evaluation('88888888-8888-8888-8888-888888888888', 10, {
  'recall@1': 0.5,
  'recall@3': 0.7,
  'recall@5': 0.85,
  'recall@10': 0.9,
  'ndcg@10': 0.75,
  'mrr@10': 0.6,
})
const QUEUED = evaluation('99999999-9999-9999-9999-999999999999', 10, {}, 'queued')

function routes(overrides: Record<string, unknown> = {}) {
  return {
    '/v1/rag/corpora': { items: [CORPUS], total: 1, limit: 50, offset: 0 },
    [`/v1/rag/corpora/${CORPUS_ID}/indexes`]: [INDEX],
    [`/v1/rag/corpora/${CORPUS_ID}/query-sets`]: [],
    '/v1/rag/evaluations': [TOP5, TOP10, QUEUED],
    '/v1/datasets': {
      items: [{ id: DATASET_ID, name: 'dolly', project_id: PROJECT_ID }],
      total: 1,
      limit: 100,
      offset: 0,
    },
    [`/v1/datasets/${DATASET_ID}/versions`]: [
      { id: VERSION_ID, dataset_id: DATASET_ID, version_no: 1, status: 'ready', row_count: 200 },
    ],
    ...overrides,
  }
}

async function openTab(name: string) {
  await userEvent.click(await screen.findByRole('tab', { name }))
}

describe('RAG page', () => {
  beforeEach(() => {
    useUiStore.setState({ activeProjectId: PROJECT_ID })
  })
  afterEach(() => {
    vi.unstubAllGlobals()
  })

  it('the corpus is deleted when its name is typed exactly', async () => {
    // The delete endpoint existed but the UI had no button for it.
    signInAsMaintainer()
    const { calls } = stubApi({
      ...routes(),
      [`DELETE /v1/rag/corpora/${CORPUS_ID}`]: { message: 'ok' },
    })
    renderWithProviders(<RagPage />)
    await userEvent.click(await screen.findByRole('button', { name: t('rag.deleteCorpus') }))
    const dialog = await screen.findByRole('dialog')
    const confirm = within(dialog).getByRole('button', { name: t('app.confirm') })
    expect(confirm).toBeDisabled()
    await userEvent.type(within(dialog).getByRole('textbox'), 'dolly-tr')
    await userEvent.click(confirm)
    await waitFor(() =>
      expect(
        calls.find((call) => call.method === 'DELETE' && call.path.endsWith(CORPUS_ID))?.body,
      ).toEqual({ confirm_name: 'dolly-tr', reason: null }),
    )
  })

  it('the index model is chosen from the catalog or from an embedding version in the project', async () => {
    // Only a Hub ID typed by hand used to be possible.
    signInAsResearcher()
    const { calls } = stubApi({
      ...routes(),
      '/v1/base-models': {
        items: [
          {
            id: 'e5-id',
            key: 'e5-small',
            display_name: 'E5 small',
            hf_id: 'intfloat/multilingual-e5-small',
            task_types: ['embedding'],
          },
          {
            id: 'bert-id',
            key: 'bert',
            display_name: 'BERTurk',
            hf_id: 'x/y',
            task_types: ['ner'],
          },
        ],
        total: 2,
        limit: 100,
        offset: 0,
      },
      [`POST /v1/rag/corpora/${CORPUS_ID}/indexes`]: INDEX,
    })
    renderWithProviders(<RagPage />)
    await openTab(t('rag.indexes'))
    await userEvent.type(await screen.findByLabelText(t('rag.indexLabel')), 'e5-katalog')
    await userEvent.click(screen.getByRole('button', { name: new RegExp(`^${t('rag.model')}`) }))
    expect(screen.queryByRole('option', { name: /BERTurk/ })).toBeNull()
    await userEvent.click(await screen.findByRole('option', { name: /E5 small/ }))
    await userEvent.click(screen.getByRole('button', { name: t('rag.createIndex') }))
    await waitFor(() =>
      expect(
        calls.find((call) => call.method === 'POST' && call.path.endsWith('/indexes'))?.body,
      ).toEqual({ label: 'e5-katalog', base_model_id: 'e5-id', normalized: true }),
    )
  })

  it('a reader does not see the delete corpus button', async () => {
    useAuthStore.setState({ user: null })
    stubApi(routes())
    renderWithProviders(<RagPage />)
    await screen.findByRole('tab', { name: t('rag.corpora') })
    expect(screen.queryByRole('button', { name: t('rag.deleteCorpus') })).toBeNull()
  })

  it('when top_k is below 10 the measured k is shown instead of @10, no 0 is written', async () => {
    stubApi(routes())
    renderWithProviders(<RagPage />)
    await openTab(t('rag.evaluations'))

    const top5Row = (await screen.findByText('0.800')).closest('tr') as HTMLElement
    expect(within(top5Row).getByText('0.700')).toBeInTheDocument()
    expect(within(top5Row).getAllByText(t('rag.measuredAtK', { k: 5 }))).toHaveLength(2)
    expect(within(top5Row).queryByText('0.000')).toBeNull()

    const top10Row = screen.getByText('0.900').closest('tr') as HTMLElement
    expect(within(top10Row).queryByText(/measured at top_k/)).toBeNull()

    // An evaluation with no result (queued) says "olculmedi", not 0.000.
    expect(screen.getAllByText(t('rag.notMeasured')).length).toBeGreaterThanOrEqual(2)
    expect(screen.queryByText('0.000')).toBeNull()
  })

  it('the comparison shows the measured k values and notes those other than @10', async () => {
    const comparison = {
      baseline: { id: TOP5.id, metrics: TOP5.results_json },
      candidate: { id: TOP5.id, metrics: TOP5.results_json },
      comparison: Object.fromEntries(
        Object.entries(TOP5.results_json).map(([key, value]) => [
          key,
          { baseline: value, candidate: value + 0.05, delta: 0.05, relative: 0.1 },
        ]),
      ),
    }
    const other = { ...TOP5, id: 'aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa' }
    stubApi(
      routes({
        '/v1/rag/evaluations': [TOP5, other],
        'POST /v1/rag/evaluations/compare': comparison,
      }),
    )
    renderWithProviders(<RagPage />)
    await openTab(t('rag.compare'))

    const selects = screen
      .getAllByRole('button')
      .filter((button) => button.getAttribute('aria-haspopup') === 'listbox')
    const pick = async (trigger: HTMLElement, index: number) => {
      await userEvent.click(trigger)
      const options = await screen.findAllByRole('option')
      await userEvent.click(options[index]!)
    }
    await pick(selects.at(-2)!, 1)
    await pick(selects.at(-1)!, 2)
    await userEvent.click(screen.getByRole('button', { name: t('rag.runComparison') }))

    const table = await screen.findByRole('table')
    const metrics = within(table)
      .getAllByRole('row')
      .slice(1)
      .map((row) => row.querySelector('td')?.textContent)
    expect(metrics).toEqual(['recall@1', 'recall@3', 'recall@5', 'ndcg@5', 'mrr@5'])
    expect(screen.getByText(t('rag.comparedAtK', { k: 5 }))).toBeInTheDocument()
  })

  it('a queued evaluation is cancelled; a finished measurement shows the device it ran on', async () => {
    // The RAG job used to have no way to cancel: the bge-reranker measurement exceeded 6 hours
    // on CPU.
    signInAsResearcher()
    const { calls } = stubApi(
      routes({
        '/v1/rag/evaluations': [{ ...TOP10, device: 'cuda' }, QUEUED],
        [`POST /v1/rag/evaluations/${QUEUED.id}/cancel`]: { message: 'ok' },
      }),
    )
    renderWithProviders(<RagPage />)
    await openTab(t('rag.evaluations'))
    expect(await screen.findByText(t('rag.devices.cuda'))).toBeInTheDocument()
    // Only the running job has the button.
    const buttons = await screen.findAllByRole('button', { name: t('rag.cancel') })
    expect(buttons).toHaveLength(1)
    await userEvent.click(buttons[0])
    const dialog = await screen.findByRole('dialog')
    expect(within(dialog).getByText(t('rag.cancelEvaluationDescription'))).toBeInTheDocument()
    await userEvent.click(within(dialog).getByRole('button', { name: t('rag.cancel') }))
    await waitFor(() =>
      expect(
        calls.some(
          (call) =>
            call.method === 'POST' && call.path === `/v1/rag/evaluations/${QUEUED.id}/cancel`,
        ),
      ).toBe(true),
    )
  })

  it('shows the embedding info in the index detail', async () => {
    stubApi(routes())
    renderWithProviders(<RagPage />)
    await openTab(t('rag.indexes'))

    await userEvent.click(await screen.findByText('e5-small'))
    const panel = await screen.findByTestId('embedding-info')
    expect(within(panel).getByText('intfloat/multilingual-e5-small')).toBeInTheDocument()
    expect(within(panel).getByText('384')).toBeInTheDocument()
    expect(within(panel).getByText(t('rag.embedding.prefixPolicies.e5'))).toBeInTheDocument()
    expect(within(panel).getByText('"passage: "')).toBeInTheDocument()
    expect(within(panel).getByText('"query: "')).toBeInTheDocument()
    expect(within(panel).getByText(/^12 of 994/)).toBeInTheDocument()
    expect(within(panel).getByText(t('rag.embedding.truncatedWarning'))).toBeInTheDocument()
  })

  it('the index error summary in the UI language; root cause and output in a separate block', async () => {
    const output = 'OSError: e5-yok is not a valid model identifier\n\n[INFO] model yukleniyor'
    stubApi(
      routes({
        [`/v1/rag/corpora/${CORPUS_ID}/indexes`]: [
          {
            ...INDEX,
            status: 'failed',
            error_message:
              'Kok neden: OSError: e5-yok is not a valid model identifier\nIndeksleme konteyneri 1 koduyla sonlandi: calisma zamani hatasi.',
            failure: {
              code: 'rag_indexing_exit',
              message: 'Indeksleme konteyneri 1 koduyla sonlandi: calisma zamani hatasi.',
              detail: { exit_code: 1, variant: 'runtime' },
              output,
            },
          },
        ],
      }),
    )
    renderWithProviders(<RagPage />)
    await openTab(t('rag.indexes'))
    const details = await screen.findByTestId('failure-details')
    expect(
      within(details).getByText(
        'The indexing container exited with a runtime error (exit code 1).',
      ),
    ).toBeInTheDocument()
    expect(within(details).queryByText(/Indeksleme konteyneri/)).toBeNull()
    expect(within(details).getByLabelText(t('jobFailure.outputLabel')).textContent).toBe(output)
  })

  it('when a failed evaluation is chosen the summary is in the UI language, the output in a separate block', async () => {
    // The evaluation carried `failure` but no screen showed it.
    const output = 'RuntimeError: CUDA out of memory'
    const failed = {
      ...evaluation('88888888-8888-8888-8888-888888888888', 10, {}, 'failed'),
      error_message:
        'Sorgu gomme konteyneri 2 koduyla sonlandi: bellek yetersiz.\n--- son cikti ---\n' + output,
      failure: {
        code: 'rag_query_embedding_exit',
        message: 'Sorgu gomme konteyneri 2 koduyla sonlandi: bellek yetersiz.',
        detail: { exit_code: 2, variant: 'oom' },
        output,
      },
      per_query_json: [],
    }
    stubApi(
      routes({
        '/v1/rag/evaluations': [failed],
        [`/v1/rag/evaluations/${failed.id}`]: failed,
      }),
    )
    renderWithProviders(<RagPage />)
    await openTab(t('rag.evaluations'))
    await userEvent.click(await screen.findByText('e5-small'))

    const details = await screen.findByTestId('failure-details')
    expect(
      within(details).getByText(
        t('jobFailure.rag_query_embedding_exit', { exit_code: 2, context: 'oom' }),
      ),
    ).toBeInTheDocument()
    expect(within(details).queryByText(/Sorgu gomme/)).toBeNull()
    expect(within(details).getByLabelText(t('jobFailure.outputLabel')).textContent).toBe(output)
    expect(screen.getByText(t('rag.evaluationFailed'))).toBeInTheDocument()
  })

  it('says "not measured" for an unmeasured index, does not invent', async () => {
    stubApi(
      routes({ [`/v1/rag/corpora/${CORPUS_ID}/indexes`]: [{ ...INDEX, embedding_info: {} }] }),
    )
    renderWithProviders(<RagPage />)
    await openTab(t('rag.indexes'))
    await userEvent.click(await screen.findByText('e5-small'))
    const panel = await screen.findByTestId('embedding-info')
    expect(within(panel).getByText(t('rag.embedding.notRecorded'))).toBeInTheDocument()
    expect(within(panel).getAllByText(t('rag.notMeasured')).length).toBeGreaterThanOrEqual(4)
  })

  it('conflict warnings are translated; no raw key is shown', async () => {
    stubApi(
      routes({
        'POST /v1/rag/chunk-preview': {
          context_ratio: 0,
          total_rows: 200,
          sampled_rows: 200,
          chunks_from_sample: 400,
          estimated_total_chunks: 400,
          is_estimate: false,
          rows_missing_text_field: 0,
          available_fields: ['text'],
          chunk_chars_min: 100,
          chunk_chars_mean: 480,
          chunk_chars_max: 512,
          estimated_tokens_per_chunk: 120,
          chunks: [],
          warnings: ['overlap_ineffective', 'overlap_clamped_by_context', 'yeni_uyari'],
          warning_details: [
            { code: 'overlap_ineffective', message: 'Cakisma neredeyse hic uygulanmiyor.' },
            { code: 'yeni_uyari', message: 'Sunucunun yeni bir uyarisi.' },
          ],
          effective_overlap_min: 40,
          overlap_effective_ratio: 0.14,
        },
      }),
    )
    renderWithProviders(<RagPage />)
    await screen.findByRole('tab', { name: t('rag.corpora') })

    const [datasetSelect, versionSelect] = screen
      .getAllByRole('button')
      .filter((button) => button.getAttribute('aria-haspopup') === 'listbox')
      .slice(1)
    await userEvent.click(datasetSelect!)
    await userEvent.click(await screen.findByRole('option', { name: 'dolly' }))
    await waitFor(() => expect(versionSelect).toBeEnabled())
    await userEvent.click(versionSelect!)
    await userEvent.click(await screen.findByRole('option', { name: /^v1/ }))

    expect(
      await screen.findByText(
        t('rag.previewWarnings.overlap_ineffective', { overlap: 64, percent: 14 }),
      ),
    ).toBeInTheDocument()
    expect(
      screen.getByText(
        t('rag.previewWarnings.overlap_clamped_by_context', { overlap: 64, applied: 40 }),
      ),
    ).toBeInTheDocument()
    // A code without a translation falls back to the server's text.
    expect(screen.getByText('Sunucunun yeni bir uyarisi.')).toBeInTheDocument()
    expect(screen.queryByText(/rag\.previewWarnings\./)).toBeNull()
  })
  it('the reranker is chosen from the catalog or a trained version and added to the body', async () => {
    const reranked = {
      ...evaluation('bbbbbbbb-bbbb-bbbb-bbbb-bbbbbbbbbbbb', 10, { 'recall@10': 0.95 }),
      rerank_top_n: 30,
      reranker_model_ref: 'BAAI/bge-reranker-v2-m3',
    }
    const { calls } = stubApi(
      routes({
        [`/v1/rag/corpora/${CORPUS_ID}/query-sets`]: [
          {
            id: QUERY_SET_ID,
            corpus_id: CORPUS_ID,
            name: 'altin',
            description: null,
            query_count: 2,
            created_at: '2026-09-25T10:00:00Z',
          },
        ],
        '/v1/rag/evaluations': [reranked],
        'POST /v1/rag/evaluations': { ...reranked, status: 'queued' },
        '/v1/base-models': {
          items: [
            {
              id: 'bm-rr',
              display_name: 'BGE Reranker v2 M3',
              hf_id: 'BAAI/bge-reranker-v2-m3',
              task_types: ['reranking'],
            },
            { id: 'bm-llm', display_name: 'Qwen', hf_id: 'Qwen/x', task_types: ['llm-sft'] },
          ],
          total: 2,
          limit: 100,
          offset: 0,
        },
        '/v1/models': {
          items: [{ id: 'm-rr', name: 'hukuk-reranker', task_type: 'reranking' }],
          total: 1,
          limit: 200,
          offset: 0,
        },
        '/v1/model-versions': {
          items: [
            { id: 'v-rr', fine_tuned_model_id: 'm-rr', version_no: 3, status: 'draft' },
            { id: 'v-old', fine_tuned_model_id: 'm-rr', version_no: 1, status: 'archived' },
          ],
          total: 2,
          limit: 200,
          offset: 0,
        },
      }),
    )
    renderWithProviders(<RagPage />)
    await openTab(t('rag.evaluations'))
    // The reranked evaluation is marked in the table.
    expect(await screen.findByText(t('rag.reranked', { count: 30 }))).toBeInTheDocument()

    const pick = async (label: string, option: RegExp) => {
      await userEvent.click(screen.getByRole('button', { name: label }))
      await userEvent.click(await screen.findByRole('option', { name: option }))
    }
    await pick(t('rag.indexLabel'), /e5-small/)
    await pick(t('rag.querySets'), /altin/)
    await userEvent.click(screen.getByRole('button', { name: t('rag.reranker') }))
    // Archived versions and models that do not rerank are not offered.
    expect(screen.queryByRole('option', { name: /hukuk-reranker v1/ })).toBeNull()
    expect(screen.queryByRole('option', { name: /Qwen/ })).toBeNull()
    await userEvent.click(await screen.findByRole('option', { name: /BGE Reranker v2 M3/ }))
    await userEvent.click(screen.getByRole('button', { name: t('rag.evaluate') }))
    await waitFor(() =>
      expect(calls.some((c) => c.method === 'POST' && c.path === '/v1/rag/evaluations')).toBe(true),
    )
    expect(
      calls.find((c) => c.method === 'POST' && c.path === '/v1/rag/evaluations')?.body,
    ).toMatchObject({ reranker_model_ref: 'BAAI/bge-reranker-v2-m3', rerank_top_n: 30 })

    // When a trained version is selected, the version ID is sent.
    await pick(t('rag.reranker'), /hukuk-reranker v3/)
    await userEvent.click(screen.getByRole('button', { name: t('rag.evaluate') }))
    await waitFor(() =>
      expect(
        calls.filter((c) => c.method === 'POST' && c.path === '/v1/rag/evaluations'),
      ).toHaveLength(2),
    )
    const second = calls.filter((c) => c.method === 'POST' && c.path === '/v1/rag/evaluations')[1]
      .body as Record<string, unknown>
    expect(second).toMatchObject({ reranker_model_version_id: 'v-rr', rerank_top_n: 30 })
    expect(second.reranker_model_ref).toBeUndefined()
  })

  it('end to end: a ready session is chosen, added to the body, the answer and reference are shown', async () => {
    const SESSION = {
      id: 'sess-1',
      project_id: PROJECT_ID,
      name: 'qwen deneme',
      status: 'ready',
      served_model_name: 'qwen-test',
      source_json: { kind: 'base_model', label: 'Qwen2.5 0.5B' },
    }
    const endToEnd = {
      ...evaluation('aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa', 10, {}),
      inference_session_id: SESSION.id,
      results_json: {
        'recall@10': 0.9,
        'ndcg@10': 0.75,
        answers: {
          queries: 2,
          answered: 2,
          failed: 0,
          scored: 1,
          answer_rouge_l: 0.6667,
          answer_exact_match: 0,
          latency_ms_p50: 812.4,
          latency_ms_p95: 900.1,
          completion_tokens_mean: 21,
          model: 'qwen-test',
          context_top_n: 3,
          max_tokens: 128,
          support_mean: 0.81,
          answers_with_unsupported_numbers: 1,
          unsupported_numbers_rate: 0.5,
          grounding_sources: 3,
        },
      },
      per_query_json: [
        {
          query: 'ssh kaba kuvvet',
          relevant: [0],
          retrieved: [0, 4],
          scores: [0.91, 0.5],
          hit: true,
          answer: 'Ardisik basarisiz SSH girisleri.',
          reference_answer: 'Ardisik basarisiz SSH oturum acma denemeleri.',
          answer_rouge_l: 0.6667,
          answer_support: 0.75,
          unsupported_numbers: ['22'],
          latency_ms: 812.4,
        },
      ],
      corpus_id: CORPUS_ID,
    }
    const { calls } = stubApi(
      routes({
        '/v1/inference/sessions': { items: [SESSION], total: 1, limit: 100, offset: 0 },
        [`/v1/rag/corpora/${CORPUS_ID}/query-sets`]: [
          {
            id: QUERY_SET_ID,
            corpus_id: CORPUS_ID,
            name: 'altin',
            description: null,
            query_count: 2,
            created_at: '2026-09-25T10:00:00Z',
          },
        ],
        '/v1/rag/evaluations': [endToEnd],
        [`/v1/rag/evaluations/${endToEnd.id}`]: endToEnd,
        'POST /v1/rag/evaluations': { ...endToEnd, status: 'queued' },
        [`/v1/rag/corpora/${CORPUS_ID}/chunks`]: [],
      }),
    )
    renderWithProviders(<RagPage />)
    await openTab(t('rag.evaluations'))

    // The end-to-end measurement is marked in the table and the answer score is visible.
    const row = (await screen.findByText('0.667')).closest('tr') as HTMLElement
    expect(within(row).getByText(t('rag.endToEnd'))).toBeInTheDocument()

    // When a session is selected in the form, generation settings open and are added to the body.
    const pick = async (label: string, option: RegExp) => {
      await userEvent.click(screen.getByRole('button', { name: label }))
      await userEvent.click(await screen.findByRole('option', { name: option }))
    }
    await pick(t('rag.indexLabel'), /e5-small/)
    await pick(t('rag.querySets'), /altin/)
    await pick(t('rag.answerSession'), /qwen deneme/)
    expect(screen.getByLabelText(t('rag.contextTopN'))).toBeInTheDocument()
    await userEvent.click(screen.getByRole('button', { name: t('rag.evaluate') }))
    await waitFor(() =>
      expect(calls.some((c) => c.method === 'POST' && c.path === '/v1/rag/evaluations')).toBe(true),
    )
    const body = calls.find((c) => c.method === 'POST' && c.path === '/v1/rag/evaluations')
      ?.body as Record<string, unknown>
    expect(body).toMatchObject({
      inference_session_id: SESSION.id,
      generation: { context_top_n: 5, max_tokens: 256, system_prompt: null },
    })

    // In the breakdown, answer and reference side by side; the score in the metric panel.
    await userEvent.click(row)
    const answers = await screen.findByTestId('rag-answers')
    expect(within(answers).getByText('0.667')).toBeInTheDocument()
    expect(within(answers).getByText(t('rag.answers.support'))).toBeInTheDocument()
    expect(within(answers).getByText('0.810')).toBeInTheDocument()
    expect(within(answers).getByText('1 / 2')).toBeInTheDocument()
    expect(within(answers).getByText(t('rag.answers.groundingHint'))).toBeInTheDocument()
    expect(await screen.findByTestId('unsupported-numbers')).toHaveTextContent(
      t('rag.answers.unsupportedNumbersList', { numbers: '22' }),
    )
    const answer = await screen.findByTestId('rag-answer')
    expect(within(answer).getByText('Ardisik basarisiz SSH girisleri.')).toBeInTheDocument()
    expect(
      within(answer).getByText('Ardisik basarisiz SSH oturum acma denemeleri.'),
    ).toBeInTheDocument()
  })
})

function escapeRe(text: string): string {
  return text.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')
}

async function pick(label: string, option: string | RegExp) {
  await userEvent.click(await screen.findByRole('button', { name: label }))
  await userEvent.click(await screen.findByRole('option', { name: option }))
}

const QUERY_SET = {
  id: QUERY_SET_ID,
  corpus_id: CORPUS_ID,
  name: 'altin',
  description: null,
  query_count: 2,
  created_at: '2026-09-25T10:00:00Z',
}

function preview(overrides: Record<string, unknown> = {}) {
  return {
    context_ratio: 0,
    total_rows: 200,
    sampled_rows: 200,
    chunks_from_sample: 400,
    estimated_total_chunks: 400,
    is_estimate: false,
    rows_missing_text_field: 0,
    available_fields: ['icerik', 'baslik'],
    chunk_chars_min: 100,
    chunk_chars_mean: 480,
    chunk_chars_max: 512,
    estimated_tokens_per_chunk: 120,
    chunks: [],
    warnings: [],
    ...overrides,
  }
}

describe('RAG page: create and inspect actions', () => {
  beforeEach(() => {
    useUiStore.setState({ activeProjectId: PROJECT_ID })
    useToastStore.setState({ toasts: [] })
    signInAsResearcher()
  })
  afterEach(() => vi.unstubAllGlobals())

  it('corpus: a domain suggestion is chosen, chunking settings go into the body; a rejection, then success', async () => {
    let refuse = true
    const { calls } = stubApi({
      ...routes(),
      'POST /v1/rag/chunk-preview': ({ body }: RecordedCall) =>
        (body as { text_field: string }).text_field === 'icerik'
          ? preview({
              chunks: [
                {
                  ordinal: 0,
                  text: 'Bolum 1 Kira sozlesmesi yazili yapilir.',
                  context: 'Bolum 1',
                },
              ],
            })
          : preview({ warnings: ['text_field_not_found'] }),
      'POST /v1/rag/corpora': () =>
        refuse
          ? apiError(409, 'rag_corpus_name_taken', 'Bu adla bir korpus zaten var.')
          : { ...CORPUS, id: 'new-corpus', name: 'soc-korpus', chunk_count: 120 },
    })
    renderWithProviders(<RagPage />)
    await pick(t('datasets.title'), 'dolly')
    await pick(t('rag.sourceVersion'), /^v1/)

    // The text field is not in the rows: the fields the server found are picked with one click.
    expect(
      await screen.findByText(t('rag.previewWarnings.text_field_not_found')),
    ).toBeInTheDocument()
    // If a hand-typed field is not in the rows either, the same warning stays.
    const textField = screen.getByRole('textbox', { name: t('rag.textField') })
    await userEvent.clear(textField)
    await userEvent.type(textField, 'metin')
    await waitFor(() =>
      expect(
        calls.some(
          (c) =>
            c.path === '/v1/rag/chunk-preview' &&
            (c.body as { text_field: string }).text_field === 'metin',
        ),
      ).toBe(true),
    )
    await userEvent.click(await screen.findByRole('button', { name: 'icerik' }))
    expect(textField).toHaveValue('icerik')
    expect(await screen.findByText('Kira sozlesmesi yazili yapilir.')).toBeInTheDocument()
    expect(screen.getByText('Bolum 1')).toBeInTheDocument()
    expect(screen.queryByText(t('rag.previewWarnings.text_field_not_found'))).toBeNull()

    await userEvent.type(
      screen.getByRole('textbox', { name: new RegExp(`^${escapeRe(t('rag.corpusName'))}`) }),
      'soc-korpus',
    )
    fireEvent.change(screen.getByRole('spinbutton', { name: t('rag.chunkSize') }), {
      target: { value: '256' },
    })
    fireEvent.change(screen.getByRole('spinbutton', { name: t('rag.chunkOverlap') }), {
      target: { value: '32' },
    })
    await userEvent.click(
      screen.getByRole('switch', { name: new RegExp(`^${escapeRe(t('rag.contextFromHeading'))}`) }),
    )
    await userEvent.type(
      screen.getByRole('textbox', { name: t('rag.contextFields') }),
      'baslik, bolum',
    )
    const create = screen.getByRole('button', { name: t('rag.createCorpus') })
    await userEvent.click(create)
    expect(await screen.findByText('Bu adla bir korpus zaten var.')).toBeInTheDocument()

    refuse = false
    await userEvent.click(create)
    await waitFor(() =>
      expect(useToastStore.getState().toasts.at(-1)).toMatchObject({
        tone: 'ok',
        title: `120 ${t('rag.chunks')}`,
      }),
    )
    const posts = calls.filter((c) => c.method === 'POST' && c.path === '/v1/rag/corpora')
    expect(posts).toHaveLength(2)
    expect(posts[1]!.body).toEqual({
      project_id: PROJECT_ID,
      name: 'soc-korpus',
      dataset_version_id: VERSION_ID,
      text_field: 'icerik',
      chunk_size: 256,
      chunk_overlap: 32,
      context_fields: ['baslik', 'bolum'],
      context_from_heading: true,
    })
    // After a successful build the error clears and the name is reset.
    expect(screen.queryByText('Bu adla bir korpus zaten var.')).toBeNull()
    expect(
      screen.getByRole('textbox', { name: new RegExp(`^${escapeRe(t('rag.corpusName'))}`) }),
    ).toHaveValue('')
  })

  it('when the corpus changes the indexes are read from that corpus; deletion is cancelled, a rejection is reported', async () => {
    signInAsMaintainer()
    const second = { ...CORPUS, id: 'corpus-2', name: 'hukuk-tr', chunk_count: 40 }
    const { calls } = stubApi({
      ...routes(),
      '/v1/rag/corpora': { items: [CORPUS, second], total: 2, limit: 50, offset: 0 },
      '/v1/rag/corpora/corpus-2/indexes': [{ ...INDEX, id: 'index-2', label: 'bge-hukuk' }],
      '/v1/rag/corpora/corpus-2/query-sets': [],
      'DELETE /v1/rag/corpora/corpus-2': apiError(
        409,
        'rag_corpus_in_use',
        'Korpusa karsi calisan bir degerlendirme var.',
      ),
    })
    renderWithProviders(<RagPage />)
    await pick(t('rag.corpus'), /^hukuk-tr/)
    await openTab(t('rag.indexes'))
    expect(await screen.findByText('bge-hukuk')).toBeInTheDocument()
    expect(calls.some((c) => c.path === '/v1/rag/corpora/corpus-2/indexes')).toBe(true)

    await userEvent.click(screen.getByRole('button', { name: t('rag.deleteCorpus') }))
    let dialog = await screen.findByRole('dialog', {
      name: t('rag.deleteCorpusTitle', { name: 'hukuk-tr' }),
    })
    await userEvent.click(within(dialog).getByRole('button', { name: t('app.cancel') }))
    expect(screen.queryByRole('dialog')).toBeNull()
    expect(calls.some((c) => c.method === 'DELETE')).toBe(false)

    await userEvent.click(screen.getByRole('button', { name: t('rag.deleteCorpus') }))
    dialog = await screen.findByRole('dialog')
    await userEvent.type(within(dialog).getByRole('textbox'), 'hukuk-tr')
    await userEvent.click(within(dialog).getByRole('button', { name: t('app.confirm') }))
    await waitFor(() =>
      expect(useToastStore.getState().toasts.at(-1)).toMatchObject({
        tone: 'danger',
        title: 'Korpusa karsi calisan bir degerlendirme var.',
      }),
    )
    expect(screen.getByRole('dialog')).toBeInTheDocument()
  })

  it('index: a Hub id by hand and a trained embedding version; cancel and the embedding panel', async () => {
    let indexRefused = false
    const running = { ...INDEX, id: 'index-run', label: 'yapiliyor', status: 'running' }
    const { calls } = stubApi({
      ...routes(),
      [`/v1/rag/corpora/${CORPUS_ID}/indexes`]: [INDEX, running],
      '/v1/models': {
        items: [{ id: 'm-emb', name: 'hukuk-gomme', task_type: 'embedding' }],
        total: 1,
        limit: 200,
        offset: 0,
      },
      '/v1/model-versions': {
        items: [{ id: 'v-emb', fine_tuned_model_id: 'm-emb', version_no: 2, status: 'validated' }],
        total: 1,
        limit: 200,
        offset: 0,
      },
      [`POST /v1/rag/corpora/${CORPUS_ID}/indexes`]: () =>
        indexRefused
          ? apiError(409, 'rag_index_model_mismatch', 'Versiyon bir gomme modeli degil.')
          : INDEX,
      'POST /v1/rag/indexes/index-run/cancel': apiError(
        409,
        'rag_job_finished',
        'Is zaten bitti; iptal edilecek bir sey yok.',
      ),
    })
    renderWithProviders(<RagPage />)
    await openTab(t('rag.indexes'))
    const label = await screen.findByLabelText(t('rag.indexLabel'))
    const create = screen.getByRole('button', { name: t('rag.createIndex') })
    await userEvent.type(label, 'hub-indeks')
    const modelRef = screen.getByRole('textbox', { name: t('rag.indexModelRef') })
    await userEvent.clear(modelRef)
    expect(create).toBeDisabled()
    await userEvent.type(modelRef, 'BAAI/bge-m3')
    await userEvent.click(create)
    await waitFor(() =>
      expect(useToastStore.getState().toasts.at(-1)).toMatchObject({
        title: t('rag.statuses.queued'),
      }),
    )
    expect(label).toHaveValue('')
    const indexPosts = () => calls.filter((c) => c.method === 'POST' && c.path.endsWith('/indexes'))
    expect(indexPosts()[0]!.body).toEqual({
      label: 'hub-indeks',
      model_ref: 'BAAI/bge-m3',
      normalized: true,
    })

    indexRefused = true
    await userEvent.type(label, 'egitilmis')
    await pick(t('rag.model'), 'hukuk-gomme v2')
    expect(screen.queryByRole('textbox', { name: t('rag.indexModelRef') })).toBeNull()
    await userEvent.click(create)
    expect(await screen.findByText('Versiyon bir gomme modeli degil.')).toBeInTheDocument()
    expect(indexPosts()[1]!.body).toEqual({
      label: 'egitilmis',
      model_version_id: 'v-emb',
      normalized: true,
    })

    // A running index is cancelled; the cancel button does not open the row's detail panel.
    await userEvent.click(screen.getByRole('button', { name: t('rag.cancel') }))
    let dialog = await screen.findByRole('dialog', { name: t('rag.cancelIndexTitle') })
    expect(screen.queryByTestId('embedding-info')).toBeNull()
    await userEvent.click(within(dialog).getByRole('button', { name: t('app.cancel') }))
    expect(screen.queryByRole('dialog')).toBeNull()
    expect(calls.some((c) => c.path.endsWith('/cancel'))).toBe(false)
    await userEvent.click(screen.getByRole('button', { name: t('rag.cancel') }))
    dialog = await screen.findByRole('dialog', { name: t('rag.cancelIndexTitle') })
    await userEvent.click(within(dialog).getByRole('button', { name: t('rag.cancel') }))
    expect(
      await screen.findByText('Is zaten bitti; iptal edilecek bir sey yok.'),
    ).toBeInTheDocument()
    expect(screen.queryByRole('dialog')).toBeNull()

    // The embedding info panel is closed.
    await userEvent.click(screen.getByText('e5-small'))
    const panel = await screen.findByTestId('embedding-info')
    await userEvent.click(within(panel).getByRole('button', { name: t('app.close') }))
    expect(screen.queryByTestId('embedding-info')).toBeNull()
    expect(screen.getByText(t('rag.embedding.pickHint'))).toBeInTheDocument()
  })

  it('a query set is built with JSON; broken JSON is explained without being sent', async () => {
    const { calls } = stubApi({
      ...routes({ [`/v1/rag/corpora/${CORPUS_ID}/query-sets`]: [QUERY_SET] }),
      [`POST /v1/rag/corpora/${CORPUS_ID}/query-sets`]: { ...QUERY_SET, id: 'qs-new' },
    })
    renderWithProviders(<RagPage />)
    await openTab(t('rag.querySets'))
    // Existing sets are listed with their query count.
    expect(await screen.findByText(`2 ${t('rag.queries')}`)).toBeInTheDocument()
    const name = screen.getAllByRole('textbox', {
      name: new RegExp(`^${escapeRe(t('rag.querySetName'))}`),
    })
    // The first field belongs to the build-from-dataset panel, the second to manual building.
    const manualName = name[name.length - 1]!
    await userEvent.type(manualName, 'elle-kume')
    const queries = screen.getByRole('textbox', { name: t('rag.queriesJson') })
    fireEvent.change(queries, { target: { value: '[{"query": "ssh",' } })
    const create = screen.getByRole('button', { name: t('rag.createQuerySet') })
    await userEvent.click(create)
    expect(await screen.findByText(t('rag.queriesJsonInvalid'))).toBeInTheDocument()
    expect(calls.some((c) => c.method === 'POST' && c.path.endsWith('/query-sets'))).toBe(false)

    fireEvent.change(queries, {
      target: { value: '[{"query": "ssh kaba kuvvet", "relevant_chunk_ordinals": [3]}]' },
    })
    await userEvent.click(create)
    await waitFor(() =>
      expect(useToastStore.getState().toasts.at(-1)).toMatchObject({
        tone: 'ok',
        title: t('rag.createQuerySet'),
      }),
    )
    expect(calls.find((c) => c.method === 'POST' && c.path.endsWith('/query-sets'))?.body).toEqual({
      name: 'elle-kume',
      queries: [{ query: 'ssh kaba kuvvet', relevant_chunk_ordinals: [3] }],
    })
    expect(manualName).toHaveValue('')
    expect(screen.queryByText(t('rag.queriesJsonInvalid'))).toBeNull()
  })

  it('evaluation: mode and system prompt are sent; a query is chosen in the breakdown, a missed chunk with its text', async () => {
    const SESSION = {
      id: 'sess-1',
      project_id: PROJECT_ID,
      name: 'qwen deneme',
      status: 'ready',
      engine: 'vllm',
      served_model_name: 'qwen-test',
      source_json: { kind: 'base_model', label: 'Qwen2.5 0.5B' },
    }
    const detailed = {
      ...TOP10,
      corpus_id: CORPUS_ID,
      per_query_json: [
        {
          query: 'ssh kaba kuvvet',
          relevant: [0],
          retrieved: [0, 4],
          scores: [0.91, 0.5],
          hit: true,
        },
        { query: 'fesih bildirimi', relevant: [7], retrieved: [4], scores: [0.42], hit: false },
      ],
    }
    let refuse = true
    const { calls } = stubApi({
      ...routes({ [`/v1/rag/corpora/${CORPUS_ID}/query-sets`]: [QUERY_SET] }),
      '/v1/rag/evaluations': [detailed],
      [`/v1/rag/evaluations/${detailed.id}`]: detailed,
      '/v1/inference/sessions': { items: [SESSION], total: 1, limit: 100, offset: 0 },
      [`/v1/rag/corpora/${CORPUS_ID}/chunks`]: ({ query }: RecordedCall) =>
        query
          .getAll('ordinals')
          .map(Number)
          .map((ordinal) => ({ ordinal, text: `parca ${ordinal} metni` })),
      'POST /v1/rag/evaluations': () =>
        refuse
          ? apiError(409, 'rag_session_not_ready', 'Yanit oturumu hazir degil.')
          : { ...detailed, status: 'queued' },
    })
    renderWithProviders(<RagPage />)
    await openTab(t('rag.evaluations'))
    await pick(t('rag.indexLabel'), /e5-small/)
    await pick(t('rag.querySets'), /altin/)
    await pick(t('rag.retrievalMode'), t('rag.modes.keyword'))
    await pick(t('rag.answerSession'), /qwen deneme/)
    await userEvent.type(
      screen.getByRole('textbox', { name: t('rag.systemPrompt') }),
      'Yalniz parcalara dayan.',
    )
    const run = screen.getByRole('button', { name: t('rag.evaluate') })
    await userEvent.click(run)
    expect(await screen.findByText('Yanit oturumu hazir degil.')).toBeInTheDocument()
    refuse = false
    await userEvent.click(run)
    await waitFor(() =>
      expect(useToastStore.getState().toasts.at(-1)).toMatchObject({
        title: t('rag.statuses.queued'),
      }),
    )
    const bodies = calls
      .filter((c) => c.method === 'POST' && c.path === '/v1/rag/evaluations')
      .map((c) => c.body)
    expect(bodies[1]).toMatchObject({
      index_id: INDEX_ID,
      query_set_id: QUERY_SET_ID,
      retrieval_mode: 'keyword',
      inference_session_id: SESSION.id,
      generation: { system_prompt: 'Yalniz parcalara dayan.' },
    })

    // Breakdown: the second query is selected; the relevant chunk that missed shows "kacirildi"
    // with its text.
    await userEvent.click(screen.getByText('e5-small', { selector: 'td' }))
    await userEvent.click(await screen.findByRole('button', { name: 'fesih bildirimi' }))
    expect(await screen.findByText(t('rag.miss'))).toBeInTheDocument()
    expect(await screen.findByText('parca 7 metni')).toBeInTheDocument()
    expect(screen.getByText('parca 4 metni')).toBeInTheDocument()
    expect(screen.queryByText(t('rag.expected'))).toBeNull()
  })
})
