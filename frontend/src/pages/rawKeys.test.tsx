import { screen, waitFor, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import DatasetsPage from './DatasetsPage'
import ExportsPage from './ExportsPage'
import LabelingPage from './LabelingPage'
import RegistryPage from './RegistryPage'
import { findRawKeys } from '@/test/rawKeys'
import { renderWithProviders } from '@/test/utils'
import { useAuthStore } from '@/store/auth'
import { useUiStore } from '@/store/ui'

/**
 * Raw key scan with real data. The smoke test runs with empty responses;
 * this file draws the pages with the data where the problem was SEEN (image
 * modality, judge scoring task, "active" status).
 */

function page<T>(items: T[]) {
  return { items, total: items.length, limit: 25, offset: 0 }
}

function stub(routes: Record<string, unknown>, calls: string[] = []) {
  vi.stubGlobal(
    'fetch',
    vi.fn(async (input: RequestInfo | URL) => {
      const url = typeof input === 'string' ? input : input.toString()
      calls.push(url)
      const path = url.split('?')[0]!
      const match = Object.keys(routes)
        .sort((a, b) => b.length - a.length)
        .find((pattern) => path.endsWith(pattern))
      const route = match ? routes[match] : { items: [], total: 0 }
      // A function can also be given for paths that look at the query string.
      const body = typeof route === 'function' ? (route as (url: string) => unknown)(url) : route
      return new Response(JSON.stringify(body), {
        status: 200,
        headers: { 'content-type': 'application/json' },
      })
    }),
  )
}

const DATASET = {
  project_id: 'p1',
  description: null,
  task_type: 'image-classification',
  dataset_format: 'image-folder',
  license: null,
  tags: [],
  classification: 'internal',
  retention_note: null,
  deidentified: null,
  created_at: '2026-09-22T10:00:00Z',
  updated_at: '2026-09-22T10:00:00Z',
}

beforeEach(() => {
  useUiStore.setState({ activeProjectId: 'p1' })
  useAuthStore.setState({
    user: {
      id: 'u1',
      email: 'r@example.com',
      display_name: 'R',
      is_active: true,
      last_login_at: null,
      roles: ['researcher'],
    } as never,
  })
})
afterEach(() => vi.unstubAllGlobals())

describe('no raw translation keys (with real data)', () => {
  it('Datasets: image and tabular modalities are translated; the row count with the plural rule', async () => {
    const version = (datasetId: string) => ({
      id: `v-${datasetId}`,
      dataset_id: datasetId,
      version_no: 1,
      status: 'ready',
      content_hash: null,
      split_hash: null,
      row_count: 150,
      size_bytes: 10,
      is_immutable: true,
      notes: null,
      derived_from_version_id: null,
      created_at: '2026-09-22T10:00:00Z',
    })
    const calls: string[] = []
    // The latest version comes in the list response (no request per row).
    stub(
      {
        '/v1/datasets': page([
          {
            ...DATASET,
            id: 'd1',
            name: 'Gorsel set',
            modality: 'image',
            latest_version: version('d1'),
            version_count: 1,
          },
          {
            ...DATASET,
            id: 'd2',
            name: 'Tablo set',
            modality: 'tabular',
            latest_version: version('d2'),
            version_count: 1,
          },
        ]),
      },
      calls,
    )
    renderWithProviders(<DatasetsPage />)
    await screen.findByText('Gorsel set')
    await waitFor(() => expect(screen.getAllByText(/150 rows|150 satir/).length).toBe(2))
    expect(screen.getByText(/^(Image|Gorsel)$/)).toBeInTheDocument()
    expect(findRawKeys(document.body)).toEqual([])
    expect(calls.filter((url) => url.includes('/versions'))).toEqual([])
  })

  it('Labeling: the judge scoring task and the state are translated', async () => {
    stub({
      '/v1/labeling/projects': [
        {
          id: 'l1',
          project_id: 'p1',
          name: 'Yargic referansi',
          description: null,
          kind: 'judge-score',
          source_dataset_version_id: 'v1',
          label_schema_json: {},
          status: 'active',
          created_at: '2026-09-22T10:00:00Z',
        },
      ],
      '/v1/datasets': page([]),
    })
    renderWithProviders(<LabelingPage />)
    await screen.findByText('Yargic referansi')
    expect(screen.getByText(/judge scoring|yargic puanlama/i)).toBeInTheDocument()
    expect(screen.queryByText('active')).toBeNull()
    expect(findRawKeys(document.body)).toEqual([])
  })

  it('Registry: the primary metric is shown, not the epoch', async () => {
    stub({
      // The summary cards ask for the `status=promoted` total separately; this record is a draft.
      '/v1/model-versions': (url: string) =>
        url.includes('status=promoted')
          ? page([])
          : page([
              {
                id: 'mv1',
                fine_tuned_model_id: 'm1',
                version_no: 2,
                source_run_id: null,
                source_checkpoint_id: null,
                status: 'draft',
                metrics_snapshot_json: { epoch: 3, 'eval/f1_macro': 0.91 },
                primary_metric: { key: 'eval/f1_macro', value: 0.91, lower_is_better: false },
                is_mock: false,
                promoted_at: null,
                notes: null,
                created_at: '2026-09-22T10:00:00Z',
                model_name: 'log-siniflandirici',
                base_model_name: 'BERTurk',
                base_model_license: 'mit',
              },
            ]),
    })
    renderWithProviders(<RegistryPage />)
    await screen.findByText('log-siniflandirici')
    expect(screen.getByText('f1_macro')).toBeInTheDocument()
    expect(screen.queryByText(/^epoch/)).toBeNull()
    expect(screen.getByRole('link', { name: /by model|model bazinda/i })).toHaveAttribute(
      'href',
      '/app/models',
    )
    expect(findRawKeys(document.body)).toEqual([])
  })
})

describe('Exports', () => {
  const EXPORTS = page([
    {
      id: 'e1',
      project_id: 'p1',
      model_version_id: 'mv1',
      target: 'gguf',
      status: 'completed',
      stage: null,
      progress_percent: 100,
      queued_at: null,
      started_at: null,
      finished_at: null,
      duration_seconds: 42,
      output_artifact_ids: ['a1'],
      tool_versions_json: {},
      base_model_license: 'apache-2.0',
      error_code: null,
      error_message: null,
      requires_gpu: false,
      created_at: '2026-09-22T10:00:00Z',
      model_name: 'log-siniflandirici',
      version_no: 2,
      artifact_count: 1,
      total_size_bytes: 400,
      directory_artifacts: 0,
      download: {
        name: 'model-Q4_K_M.gguf',
        path: 'exports/x/model-Q4_K_M.gguf',
        bucket: 'exports',
        size_bytes: 400,
        artifact_type: 'gguf',
      },
    },
    {
      id: 'e2',
      project_id: 'p1',
      model_version_id: 'mv1',
      target: 'bundle-zip',
      status: 'failed',
      stage: null,
      progress_percent: 0,
      queued_at: null,
      started_at: null,
      finished_at: null,
      duration_seconds: null,
      output_artifact_ids: [],
      tool_versions_json: {},
      base_model_license: null,
      error_code: 'launch_failed',
      error_message: 'Sablon local-process ile calistirilamaz.',
      requires_gpu: false,
      created_at: '2026-09-22T10:00:00Z',
      model_name: 'log-siniflandirici',
      version_no: 2,
      artifact_count: 0,
      total_size_bytes: 0,
      directory_artifacts: 0,
      download: null,
    },
  ])

  it('"model vN" instead of a hash, the failure reason and the download button in the row', async () => {
    const calls: string[] = []
    stub(
      {
        '/v1/exports': EXPORTS,
        '/download-url': { url: 'http://minio/x', curl: 'curl x' },
      },
      calls,
    )
    const open = vi.fn()
    vi.stubGlobal('open', open)
    const user = userEvent.setup()
    renderWithProviders(<ExportsPage />)

    expect(await screen.findAllByText('log-siniflandirici v2')).toHaveLength(2)
    expect(screen.queryByText('mv1')).toBeNull()
    expect(screen.getByText('Sablon local-process ile calistirilamaz.')).toBeInTheDocument()

    const row = screen.getByText('Sablon local-process ile calistirilamaz.').closest('tr')!
    expect(within(row).queryByRole('button', { name: /download|indir/i })).toBeNull()

    await user.click(screen.getByRole('button', { name: /model-Q4_K_M\.gguf/ }))
    await waitFor(() => expect(open).toHaveBeenCalledWith('http://minio/x', '_blank', 'noopener'))
    expect(calls.some((url) => url.includes('/v1/model-versions/mv1/download-url'))).toBe(true)
    expect(findRawKeys(document.body)).toEqual([])
  })

  it('in the detail a copyable usage command by target', async () => {
    stub({
      '/v1/exports': EXPORTS,
      '/v1/exports/e1': {
        ...EXPORTS.items[0],
        config_json: {},
        log_tail: null,
        artifacts: [
          {
            name: 'model-Q4_K_M.gguf',
            path: 'exports/x/model-Q4_K_M.gguf',
            size_bytes: 400,
            sha256: 'abc',
            created_at: null,
            artifact_id: 'a1',
            artifact_type: 'gguf',
            bucket: 'exports',
          },
        ],
      },
    })
    const user = userEvent.setup()
    renderWithProviders(<ExportsPage />)
    const cell = (await screen.findAllByText('log-siniflandirici v2'))[0]!
    await user.click(cell.closest('tr')!.querySelector('td:nth-child(2)')!)
    expect(await screen.findByText(/how to use|nasil kullanilir/i)).toBeInTheDocument()
    expect(screen.getByText('llama-cli -m ./model-Q4_K_M.gguf -cnv')).toBeInTheDocument()
  })
})
