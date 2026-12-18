import { QueryClientProvider } from '@tanstack/react-query'
import { render, screen, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { MemoryRouter } from 'react-router-dom'
import { afterEach, describe, expect, it, vi } from 'vitest'
import ExportsPage from './ExportsPage'
import i18n from '@/i18n'
import { useAuthStore } from '@/store/auth'
import { createTestQueryClient } from '@/test/utils'

const GGUF_ID = 'aaaaaaaa-1111-2222-3333-444444444444'
const HUB_ID = 'bbbbbbbb-1111-2222-3333-444444444444'
const RUNNING_ID = 'cccccccc-1111-2222-3333-444444444444'
const FAILED_ID = 'dddddddd-1111-2222-3333-444444444444'

type Call = { method: string; url: string; body: unknown }

function job(id: string, target: string, status: string) {
  return {
    id,
    project_id: 'p1',
    model_version_id: 'mv1',
    target,
    status,
    stage: null,
    progress_percent: status === 'completed' ? 100 : 10,
    queued_at: null,
    started_at: null,
    finished_at: null,
    duration_seconds: 12,
    output_artifact_ids: [],
    tool_versions_json: {},
    base_model_license: 'apache-2.0',
    error_code: null,
    error_message: null,
    requires_gpu: false,
    created_at: '2026-01-01T00:00:00Z',
    model_name: 'soc-asistani',
    version_no: 2,
    artifact_count: 1,
    total_size_bytes: 1024,
  }
}

const JOBS = [
  job(GGUF_ID, 'gguf', 'completed'),
  job(HUB_ID, 'huggingface-hub', 'completed'),
  job(RUNNING_ID, 'gguf', 'running'),
  {
    ...job(FAILED_ID, 'gguf', 'failed'),
    error_code: 'launch_failed',
    error_message: 'docker: image not found',
    // The server builds the summary from the error code; the exception text is raw output.
    failure: {
      code: 'export_launch_failed',
      message: 'Disa aktarim konteyneri baslatilamadi.',
      detail: {},
      output: 'docker: image not found',
    },
  },
]

function stubApi(): Call[] {
  const calls: Call[] = []
  vi.stubGlobal(
    'fetch',
    vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = (typeof input === 'string' ? input : input.toString()).split('?')[0]!
      const method = init?.method ?? 'GET'
      const body = typeof init?.body === 'string' ? JSON.parse(init.body) : undefined
      calls.push({ method, url, body })
      let payload: unknown = {}
      if (url.endsWith('/v1/exports')) {
        payload = { items: JOBS, total: JOBS.length, limit: 25, offset: 0 }
      } else if (method === 'GET') {
        const id = url.split('/').pop()!
        const base = JOBS.find((item) => item.id === id)!
        const external = base.target === 'huggingface-hub'
        payload = {
          ...base,
          config_json: {},
          log_tail: null,
          artifacts: [
            {
              name: external ? 'huggingface-hub' : 'model-Q4_K_M.gguf',
              path: external
                ? 'https://huggingface.co/kurum/model/commit/abc'
                : `exports/mv1/gguf/${id}/model-Q4_K_M.gguf`,
              size_bytes: 1024,
              sha256: null,
              created_at: null,
              artifact_id: null,
              artifact_type: external ? 'hub-publication' : 'gguf',
              bucket: external ? 'external' : 'exports',
            },
          ],
        }
      } else if (url.endsWith('/delete')) {
        payload = { message: 'ok', objects_removed: 1, freed_bytes: 1024, artifacts_removed: 1 }
      }
      return new Response(JSON.stringify(payload), {
        status: 200,
        headers: { 'content-type': 'application/json' },
      })
    }),
  )
  return calls
}

function renderPage() {
  useAuthStore.setState({
    user: {
      id: 'u1',
      email: 'a@b.c',
      display_name: 'A',
      is_active: true,
      last_login_at: null,
      roles: ['researcher'],
    } as never,
    isReady: true,
  })
  return render(
    <QueryClientProvider client={createTestQueryClient()}>
      <MemoryRouter>
        <ExportsPage />
      </MemoryRouter>
    </QueryClientProvider>,
  )
}

async function openRow(index: number) {
  const links = await screen.findAllByRole('link', { name: 'soc-asistani v2' })
  const row = links[index]!.closest('tr')!
  await userEvent.click(within(row).getAllByRole('cell')[1]!)
}

describe('Export deletion', () => {
  afterEach(() => vi.unstubAllGlobals())

  it('a finished export is deleted with target-id confirmation', async () => {
    const calls = stubApi()
    renderPage()
    await openRow(0)

    await userEvent.click(await screen.findByRole('button', { name: /Delete export/ }))
    const dialog = await screen.findByRole('dialog', { name: 'Delete export' })
    expect(within(dialog).getByText('gguf-aaaaaaaa')).toBeInTheDocument()
    await userEvent.type(within(dialog).getByRole('textbox'), 'gguf-aaaaaaaa')
    await userEvent.click(within(dialog).getByRole('button', { name: 'Confirm' }))

    await vi.waitFor(() => {
      const deletion = calls.find((call) => call.url.endsWith(`/v1/exports/${GGUF_ID}/delete`))
      expect(deletion?.body).toMatchObject({ confirm_name: 'gguf-aaaaaaaa' })
    })
  })

  it('the record of a Hub publish is not deleted; the publish address can be opened', async () => {
    stubApi()
    renderPage()
    await openRow(1)

    expect(
      await screen.findByText(/record of a Hugging Face publication is kept/),
    ).toBeInTheDocument()
    expect(screen.queryByRole('button', { name: /Delete export/ })).not.toBeInTheDocument()
    expect(screen.getByRole('link', { name: 'Open' })).toHaveAttribute(
      'href',
      'https://huggingface.co/kurum/model/commit/abc',
    )
  })

  it('a running export cannot be deleted (it is cancelled first)', async () => {
    stubApi()
    renderPage()
    await openRow(2)

    expect(await screen.findByText('model-Q4_K_M.gguf')).toBeInTheDocument()
    expect(screen.queryByRole('button', { name: /Delete export/ })).not.toBeInTheDocument()
  })
})

describe('Failed export', () => {
  afterEach(() => vi.unstubAllGlobals())

  it('summary in the UI language in the row and the detail; the exception text in a separate block', async () => {
    stubApi()
    renderPage()
    const summary = i18n.t('jobFailure.export_launch_failed')
    // Row: a summary instead of a raw code or an ASCII Turkish sentence.
    expect(await screen.findByText(summary)).toBeInTheDocument()
    expect(screen.queryByText('Disa aktarim konteyneri baslatilamadi.')).toBeNull()

    await openRow(3)
    const detail = await screen.findByTestId('export-detail')
    // The title is no longer the raw `launch_failed` code.
    expect(within(detail).queryByText('launch_failed')).toBeNull()
    expect(within(detail).getByText(summary)).toBeInTheDocument()
    expect(within(detail).getByLabelText(i18n.t('jobFailure.outputLabel'))).toHaveTextContent(
      'docker: image not found',
    )
  })
})
