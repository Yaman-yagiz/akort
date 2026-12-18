import { screen, waitFor, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { Route, Routes, useLocation, useParams } from 'react-router-dom'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import RunsPage from './RunsPage'
import { apiError, stubApi, type RecordedCall } from '@/components/domain/lifecycle.testing'
import i18n from '@/i18n'
import { renderWithProviders } from '@/test/utils'
import { useAuthStore } from '@/store/auth'
import { useUiStore } from '@/store/ui'

function job(index: number, overrides: Record<string, unknown> = {}) {
  return {
    id: `job-${index}`,
    project_id: 'p1',
    name: `kosu-${index}`,
    template_key: 'text-classification',
    template_version: '1',
    status: 'completed',
    stage: 'done',
    priority: 100,
    dataset_version_id: null,
    base_model_id: null,
    fine_tuned_model_id: null,
    estimated_vram_mb: 1500,
    queued_at: null,
    started_at: '2026-09-20T10:00:00Z',
    finished_at: '2026-09-20T10:01:00Z',
    error_code: null,
    error_message: null,
    provider_kind: 'local-process',
    is_mock: false,
    tags: [],
    retry_of_job_id: null,
    created_at: '2026-09-20T10:00:00Z',
    primary_metric: { key: 'eval/f1_macro', value: 0.8 + index / 100, lower_is_better: false },
    ...overrides,
  }
}

const JOBS = [
  ...Array.from({ length: 6 }, (_, index) => job(index)),
  job(9, {
    status: 'failed',
    stage: 'loading_model',
    error_code: 'oom',
    error_message: 'CUDA out of memory',
    primary_metric: null,
  }),
]

function stub(urls: string[] = []) {
  vi.stubGlobal(
    'fetch',
    vi.fn(async (input: RequestInfo | URL) => {
      const url = typeof input === 'string' ? input : input.toString()
      urls.push(url)
      let body: unknown = { items: [], total: 0, limit: 25, offset: 0 }
      if (url.includes('/training/jobs'))
        body = { items: JOBS, total: JOBS.length, limit: 25, offset: 0 }
      if (url.includes('/templates') || url.includes('/saved-views')) body = []
      return new Response(JSON.stringify(body), {
        status: 200,
        headers: { 'content-type': 'application/json' },
      })
    }),
  )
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

describe('Trainings table', () => {
  it('selection is a real checkbox, not a switch', async () => {
    stub()
    renderWithProviders(<RunsPage />, { route: '/app/runs' })
    await screen.findByText('kosu-0')
    const boxes = screen.getAllByRole('checkbox')
    expect(boxes.length).toBe(JOBS.length)
    expect(screen.queryAllByRole('switch')).toHaveLength(0)
    expect(boxes[0]).toHaveAttribute('aria-checked', 'false')
    expect(boxes[0]).toHaveAccessibleName(/kosu-0/)
  })

  it('the selection bar says "Compare N runs" and goes to the correct address', async () => {
    stub()
    const user = userEvent.setup()
    renderWithProviders(<RunsPage />, { route: '/app/runs' })
    await screen.findByText('kosu-0')

    await user.click(screen.getByRole('checkbox', { name: /kosu-0/ }))
    const bar = screen.getByRole('region', { name: /1/ })
    // Comparison is not possible with a single selection: the button says so.
    expect(within(bar).getByRole('button', { name: /one more|bir egitim daha/i })).toBeDisabled()

    await user.click(screen.getByRole('checkbox', { name: /kosu-1/ }))
    const compare = await screen.findByRole('link', { name: /compare 2|2 egitimi/i })
    expect(compare).toHaveAttribute('href', '/app/runs/compare?jobs=job-0,job-1')

    await user.click(
      within(screen.getByRole('region')).getByRole('button', { name: /clear|temizle/i }),
    )
    expect(screen.queryByRole('region')).not.toBeInTheDocument()
  })

  it('at most 5 runs can be selected; the sixth is locked', async () => {
    stub()
    const user = userEvent.setup()
    renderWithProviders(<RunsPage />, { route: '/app/runs' })
    await screen.findByText('kosu-0')
    for (const index of [0, 1, 2, 3, 4]) {
      await user.click(screen.getByRole('checkbox', { name: new RegExp(`kosu-${index}`) }))
    }
    expect(screen.getByRole('checkbox', { name: /kosu-5/ })).toBeDisabled()
    expect(screen.getByRole('link', { name: /compare 5|5 egitimi/i })).toBeInTheDocument()
  })

  it('a failed row shows the error, not the stage; there is a primary metric column', async () => {
    stub()
    renderWithProviders(<RunsPage />, { route: '/app/runs' })
    await screen.findByText('kosu-9')
    const row = screen.getByText('kosu-9').closest('tr')!
    expect(within(row).getByText(/OOM/)).toBeInTheDocument()
    expect(within(row).queryByText(/loading model|model yukleniyor/i)).toBeNull()
    expect(
      screen.getByRole('columnheader', { name: /primary metric|birincil metrik/i }),
    ).toBeVisible()
    expect(screen.getAllByText('f1_macro').length).toBeGreaterThan(0)
  })

  it('filters have a visible label and the state comes from the URL', async () => {
    const urls: string[] = []
    stub(urls)
    renderWithProviders(<RunsPage />, { route: '/app/runs?status=failed' })
    await screen.findByText('kosu-0')
    expect(screen.getAllByText(/^(status|durum)$/i).length).toBeGreaterThan(0)
    expect(screen.getAllByText(/^(template|sablon)$/i).length).toBeGreaterThan(0)
    await waitFor(() =>
      expect(
        urls.some((url) => url.includes('/training/jobs') && url.includes('status=failed')),
      ).toBe(true),
    )
  })
})

/* ------------------------------ Filter actions ------------------------------ */

const t = (key: string, options?: Record<string, unknown>) => String(i18n.t(key, options))

function Where() {
  const location = useLocation()
  return <p data-testid="where">{location.pathname + location.search}</p>
}

function JobPage() {
  const { jobId } = useParams()
  return <p data-testid="job-page">{jobId}</p>
}

function mountRuns(extra: Record<string, unknown> = {}) {
  const api = stubApi({
    'GET /v1/training/jobs': (call: RecordedCall) => ({
      items: JOBS,
      total: 60,
      limit: 25,
      offset: Number(call.query.get('offset') ?? 0),
    }),
    'GET /v1/templates': [
      { key: 'text-classification', name: 'Metin Siniflandirma' },
      { key: 'llm-sft-lora', name: 'LLM SFT' },
    ],
    'GET /v1/saved-views': [],
    ...extra,
  })
  renderWithProviders(
    <Routes>
      <Route
        path="/app/runs"
        element={
          <>
            <RunsPage />
            <Where />
          </>
        }
      />
      <Route path="/app/runs/:jobId" element={<JobPage />} />
    </Routes>,
    { route: '/app/runs' },
  )
  return api
}

const jobQueries = (calls: RecordedCall[]) =>
  calls.filter((call) => call.method === 'GET' && call.path === '/v1/training/jobs')
const lastQuery = (calls: RecordedCall[]) => jobQueries(calls).at(-1)!.query

async function choose(label: string, option: string) {
  await userEvent.click(screen.getByRole('button', { name: label }))
  await userEvent.click(await screen.findByRole('option', { name: option }))
}

describe('Trainings: filters and navigation', () => {
  it('state, template and search are written into the request; the page goes back to the start; the state is written into the address', async () => {
    const { calls } = mountRuns()
    await screen.findByText('kosu-0')

    // Goes to the second page; when the filter changes it goes back to the first page.
    await userEvent.click(screen.getAllByRole('button', { name: t('app.next') })[0]!)
    await waitFor(() => expect(lastQuery(calls).get('offset')).toBe('25'))

    await choose(t('insights.runs.status'), t('training.statuses.failed'))
    await waitFor(() => expect(lastQuery(calls).get('status')).toBe('failed'))
    expect(lastQuery(calls).get('offset')).toBe('0')
    expect(screen.getByTestId('where')).toHaveTextContent('/app/runs?status=failed')

    // Template options in the UI language (not the server's ASCII Turkish name).
    await userEvent.click(screen.getByRole('button', { name: t('insights.runs.template') }))
    expect(screen.queryByRole('option', { name: 'Metin Siniflandirma' })).toBeNull()
    await userEvent.click(
      await screen.findByRole('option', {
        name: t('trainingForm.templateNames.text-classification'),
      }),
    )
    await waitFor(() => expect(lastQuery(calls).get('template_key')).toBe('text-classification'))

    await userEvent.type(screen.getByRole('textbox', { name: t('app.search') }), 'kosu-9')
    await waitFor(() => expect(lastQuery(calls).get('search')).toBe('kosu-9'))

    await choose(t('insights.runs.status'), t('insights.runs.allStatuses'))
    await waitFor(() => expect(lastQuery(calls).get('status')).toBeNull())
    expect(screen.getByTestId('where')).toHaveTextContent(/^\/app\/runs$/)
  })

  it('a saved view changes the filters and the address together', async () => {
    const { calls } = mountRuns({
      'GET /v1/saved-views': [
        {
          id: 'view-1',
          name: 'Basarisiz SFT',
          page: 'runs',
          params_json: { status: 'failed', template: 'llm-sft-lora', search: 'oom' },
        },
      ],
    })
    await screen.findByText('kosu-0')
    await choose(t('views.title'), 'Basarisiz SFT')
    await waitFor(() => {
      const query = lastQuery(calls)
      expect([query.get('status'), query.get('template_key'), query.get('search')]).toEqual([
        'failed',
        'llm-sft-lora',
        'oom',
      ])
    })
    expect(screen.getByRole('textbox', { name: t('app.search') })).toHaveValue('oom')
    expect(screen.getByTestId('where')).toHaveTextContent('/app/runs?status=failed')
  })

  it("clicking a row and the name link go to the run's page", async () => {
    mountRuns()
    const row = (await screen.findByText('kosu-3')).closest('tr')!
    await userEvent.click(within(row).getByText('text-classification'))
    expect(await screen.findByTestId('job-page')).toHaveTextContent('job-3')
  })

  it('the name link does not separately trigger the row click', async () => {
    mountRuns()
    await userEvent.click(await screen.findByRole('link', { name: 'kosu-2' }))
    expect(await screen.findByTestId('job-page')).toHaveTextContent('job-2')
  })

  it('if the list fails to load "retry" requests it again', async () => {
    let reads = 0
    mountRuns({
      'GET /v1/training/jobs': () =>
        ++reads === 1
          ? apiError(500, 'internal_error', 'x')
          : { items: JOBS, total: JOBS.length, limit: 25, offset: 0 },
    })
    await userEvent.click(await screen.findByRole('button', { name: t('app.retry') }))
    expect(await screen.findByText('kosu-0')).toBeInTheDocument()
  })
})
