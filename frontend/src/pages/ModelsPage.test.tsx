import { screen, waitFor, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import ModelsPage from './ModelsPage'
import i18n from '@/i18n'
import { renderWithProviders } from '@/test/utils'
import {
  CHECKPOINTS,
  JOB_ID,
  PROJECT_ID,
  RUN_ID,
  apiError,
  makeJob,
  makeVersion,
  page,
  signInAsResearcher,
  stubApi,
} from '@/components/domain/lifecycle.testing'
import { useUiStore } from '@/store/ui'

const t = (key: string, options?: Record<string, unknown>) => i18n.t(key, options)

const MODEL = {
  id: 'model-1',
  project_id: PROJECT_ID,
  name: 'log-siniflandirici',
  description: null,
  base_model_id: null,
  task_type: 'text-classification',
  modality: 'text',
  created_at: '2026-09-20T10:00:00Z',
}

describe('Models', () => {
  beforeEach(() => {
    signInAsResearcher()
    useUiStore.setState({ activeProjectId: PROJECT_ID })
  })
  afterEach(() => {
    useUiStore.setState({ activeProjectId: null })
    vi.unstubAllGlobals()
  })

  it('the primary metric in the version row, not eval/loss', async () => {
    stubApi({
      '/v1/models': page([{ ...MODEL, latest_version: makeVersion(), version_count: 1 }]),
    })
    renderWithProviders(<ModelsPage />)
    const row = await screen.findByRole('link', { name: /v2/ })
    expect(row).toHaveTextContent('f1_macro 0.81')
    expect(row).not.toHaveTextContent('eval/loss')
  })

  it('no version request per row; the latest version and the count come from the list response', async () => {
    const models = Array.from({ length: 6 }, (_, index) => ({
      ...MODEL,
      id: `model-${index}`,
      name: `model-${index}`,
      latest_version: makeVersion({ id: `ver-${index}`, fine_tuned_model_id: `model-${index}` }),
      version_count: 1,
    }))
    const { calls } = stubApi({ '/v1/models': page(models) })
    renderWithProviders(<ModelsPage />)
    expect(await screen.findAllByRole('link', { name: /v2/ })).toHaveLength(6)
    // No N+1: a single list request for 6 cards.
    expect(calls.filter((call) => call.path.endsWith('/versions'))).toHaveLength(0)
    expect(calls.filter((call) => call.path === '/v1/models')).toHaveLength(1)
  })

  it('versions after five are not cut off: "see all" opens them all, it does not say "none" while loading', async () => {
    const versions = Array.from({ length: 7 }, (_, index) =>
      makeVersion({ id: `ver-${7 - index}`, version_no: 7 - index }),
    )
    let release: (value: unknown) => void = () => {}
    const pending = new Promise((resolve) => {
      release = resolve
    })
    const { calls } = stubApi({
      '/v1/models': page([{ ...MODEL, latest_version: versions[0], version_count: 7 }]),
      '/v1/models/model-1/versions': versions,
    })
    const inner = globalThis.fetch
    vi.stubGlobal('fetch', async (input: RequestInfo | URL, init?: RequestInit) => {
      if (String(input).includes('/versions')) await pending
      return inner(input, init)
    })
    renderWithProviders(<ModelsPage />)

    expect(await screen.findByText(t('models.versionCount', { count: 7 }))).toBeInTheDocument()
    expect(screen.getAllByRole('link', { name: /^v\d/ })).toHaveLength(1)
    const toggle = screen.getByRole('button', { name: t('models.showAllVersions', { count: 7 }) })
    expect(toggle).toHaveAttribute('aria-expanded', 'false')

    await userEvent.click(toggle)
    // The request is still running: "Henuz versiyon yok" is not shown.
    expect(screen.queryByText(t('flows.models.noVersions'))).toBeNull()
    release(null)
    await waitFor(() => expect(screen.getAllByRole('link', { name: /^v\d/ })).toHaveLength(7))
    expect(screen.getByRole('button', { name: t('models.hideAllVersions') })).toHaveAttribute(
      'aria-expanded',
      'true',
    )
    expect(calls.filter((call) => call.path.endsWith('/versions'))).toHaveLength(1)
  })

  it('a model without versions: "no versions" without waiting for a request', async () => {
    stubApi({ '/v1/models': page([{ ...MODEL, latest_version: null, version_count: 0 }]) })
    renderWithProviders(<ModelsPage />)
    expect(await screen.findByText(t('flows.models.noVersions'))).toBeInTheDocument()
    expect(screen.queryByRole('button', { name: /\(\d+\)/ })).toBeNull()
  })

  it('in the empty state, a way to create a version from completed trainings', async () => {
    const { calls } = stubApi({
      '/v1/models': page([]),
      '/v1/training/jobs': page([makeJob()]),
      [`/v1/training/jobs/${JOB_ID}`]: makeJob(),
      [`/v1/runs/${RUN_ID}/checkpoints`]: CHECKPOINTS,
    })
    renderWithProviders(<ModelsPage />)
    expect(
      await screen.findByText(t('flows.models.completedRuns', { count: 1 })),
    ).toBeInTheDocument()
    const jobsCall = calls.find((call) => call.path === '/v1/training/jobs')
    expect(jobsCall?.query.getAll('status')).toEqual(['completed'])

    const item = screen.getByRole('link', { name: 'log-siniflandirici' }).closest('li')!
    await userEvent.click(within(item).getByRole('button', { name: t('models.createVersion') }))
    const dialog = await screen.findByRole('dialog', { name: t('models.createVersion') })
    // Cancel closes the dialog; no version request is sent.
    await userEvent.click(within(dialog).getByRole('button', { name: t('app.cancel') }))
    expect(screen.queryByRole('dialog')).toBeNull()
    expect(calls.some((call) => call.method === 'POST')).toBe(false)
  })

  it('if all versions fail to load an error and retry; retrying fetches the list', async () => {
    let fail = true
    const versions = [
      makeVersion({ id: 'ver-2', version_no: 2 }),
      makeVersion({ id: 'ver-1', version_no: 1 }),
    ]
    const { calls } = stubApi({
      '/v1/models': page([{ ...MODEL, latest_version: versions[0], version_count: 2 }]),
      '/v1/models/model-1/versions': () =>
        fail ? apiError(503, 'service_unavailable', 'Veritabani yanit vermiyor.') : versions,
    })
    renderWithProviders(<ModelsPage />)
    await userEvent.click(
      await screen.findByRole('button', { name: t('models.showAllVersions', { count: 2 }) }),
    )
    const retry = await screen.findByRole('button', { name: t('app.retry') })
    fail = false
    await userEvent.click(retry)
    await waitFor(() => expect(screen.getAllByRole('link', { name: /^v\d/ })).toHaveLength(2))
    expect(calls.filter((call) => call.path === '/v1/models/model-1/versions')).toHaveLength(2)
  })
})
