import { screen, waitFor, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { Route, Routes, useLocation } from 'react-router-dom'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import DatasetsPage from './DatasetsPage'
import i18n from '@/i18n'
import { renderWithProviders } from '@/test/utils'
import {
  PROJECT_ID,
  apiError,
  page,
  signInAsResearcher,
  stubApi,
  type RecordedCall,
} from '@/components/domain/lifecycle.testing'
import { useUiStore } from '@/store/ui'

const t = (key: string, options?: Record<string, unknown>) => i18n.t(key, options)

function dataset(index: number, versionCount: number) {
  return {
    id: `ds-${index}`,
    project_id: PROJECT_ID,
    name: `veri-${index}`,
    description: null,
    modality: 'text',
    task_type: 'text-classification',
    dataset_format: 'text-classification',
    license: null,
    tags: [],
    classification: 'internal',
    retention_note: null,
    deidentified: null,
    created_at: '2026-09-20T10:00:00Z',
    updated_at: '2026-09-20T10:00:00Z',
    latest_version: {
      id: `dsv-${index}`,
      dataset_id: `ds-${index}`,
      version_no: versionCount,
      status: 'ready',
      content_hash: null,
      split_hash: null,
      row_count: 200,
      size_bytes: 1024,
      is_immutable: true,
      notes: null,
      derived_from_version_id: null,
      created_at: '2026-09-20T10:00:00Z',
    },
    version_count: versionCount,
  }
}

describe('Dataset list', () => {
  beforeEach(() => {
    signInAsResearcher()
    useUiStore.setState({ activeProjectId: PROJECT_ID })
  })
  afterEach(() => {
    useUiStore.setState({ activeProjectId: null })
    vi.unstubAllGlobals()
  })

  it('no version request per row; a "see all" deep link for multiple versions', async () => {
    const { calls } = stubApi({
      '/v1/datasets': page([dataset(1, 3), dataset(2, 1)]),
    })
    renderWithProviders(<DatasetsPage />)

    const all = await screen.findByRole('link', {
      name: t('datasets.listAllVersions', { count: 3 }),
    })
    expect(all).toHaveAttribute('href', '/app/datasets/ds-1?tab=versions')
    // A dataset with a single version has no link.
    const single = screen.getByRole('link', { name: 'veri-2' }).closest('tr')!
    expect(within(single).queryByRole('link', { name: /\(\d+\)/ })).toBeNull()
    expect(calls.filter((call) => call.path.includes('/versions'))).toHaveLength(0)
  })
})

/* ------------------------------ Filter and navigation ------------------------------ */

function Where() {
  const location = useLocation()
  return <p data-testid="where">{location.pathname + location.search}</p>
}

function mountList(routes: Record<string, unknown>) {
  const api = stubApi(routes)
  renderWithProviders(
    <Routes>
      <Route path="/app/datasets" element={<DatasetsPage />} />
      <Route path="/app/datasets/:datasetId" element={<Where />} />
    </Routes>,
    { route: '/app/datasets' },
  )
  return api
}

const listQueries = (calls: RecordedCall[]) =>
  calls.filter((call) => call.method === 'GET' && call.path === '/v1/datasets')

describe('Datasets: filter, navigation and errors', () => {
  beforeEach(() => {
    signInAsResearcher()
    useUiStore.setState({ activeProjectId: PROJECT_ID })
  })
  afterEach(() => {
    useUiStore.setState({ activeProjectId: null })
    vi.unstubAllGlobals()
  })

  const paged = (call: RecordedCall) => ({
    items: [dataset(1, 3), dataset(2, 1)],
    total: 60,
    limit: 25,
    offset: Number(call.query.get('offset') ?? 0),
  })

  it('search and modality are written into the request; changing a filter goes back to the first page', async () => {
    const { calls } = mountList({ 'GET /v1/datasets': paged })
    await screen.findByText('veri-1')
    await userEvent.click(screen.getAllByRole('button', { name: t('app.next') })[0]!)
    await waitFor(() => expect(listQueries(calls).at(-1)?.query.get('offset')).toBe('25'))

    await userEvent.type(screen.getByPlaceholderText(t('app.search')), 'soc')
    await waitFor(() => expect(listQueries(calls).at(-1)?.query.get('search')).toBe('soc'))
    expect(listQueries(calls).at(-1)?.query.get('offset')).toBe('0')

    await userEvent.click(screen.getAllByRole('button', { name: t('app.next') })[0]!)
    await userEvent.click(screen.getByRole('button', { name: t('datasets.modality') }))
    await userEvent.click(
      await screen.findByRole('option', { name: t('datasets.modalities.audio') }),
    )
    await waitFor(() => expect(listQueries(calls).at(-1)?.query.get('modality')).toBe('audio'))
    expect(listQueries(calls).at(-1)?.query.get('offset')).toBe('0')
  })

  it('clicking a row goes to the dataset, the "all versions" link to the versions tab', async () => {
    mountList({ 'GET /v1/datasets': paged })
    const row = (await screen.findByText('veri-2')).closest('tr')!
    await userEvent.click(within(row).getByText('text-classification'))
    expect(await screen.findByTestId('where')).toHaveTextContent('/app/datasets/ds-2')
  })

  it('the "all versions" link does not trigger the row click', async () => {
    mountList({ 'GET /v1/datasets': paged })
    await userEvent.click(
      await screen.findByRole('link', { name: t('datasets.listAllVersions', { count: 3 }) }),
    )
    // If the row click had also fired, it would go to the details without the tab.
    expect(await screen.findByTestId('where')).toHaveTextContent('/app/datasets/ds-1?tab=versions')
  })

  it('the import from a remote source dialog opens and closes', async () => {
    mountList({ 'GET /v1/datasets': page([]) })
    expect(await screen.findByText(t('datasets.emptyTitle'))).toBeInTheDocument()
    await userEvent.click(screen.getByRole('button', { name: t('datasets.import.start') }))
    const dialog = await screen.findByRole('dialog', { name: t('datasets.import.title') })
    await userEvent.click(within(dialog).getByRole('button', { name: t('app.cancel') }))
    expect(screen.queryByRole('dialog')).toBeNull()
  })

  it('if the list fails to load it writes the reason and "retry" requests it again', async () => {
    let reads = 0
    mountList({
      'GET /v1/datasets': () =>
        ++reads === 1
          ? apiError(503, 'storage_unavailable', 'Veritabani yanit vermiyor')
          : page([dataset(1, 1)]),
    })
    await userEvent.click(await screen.findByRole('button', { name: t('app.retry') }))
    expect(await screen.findByText('veri-1')).toBeInTheDocument()
  })

  it('a permission rejection is written as a permission error, not "unexpected error"', async () => {
    mountList({
      'GET /v1/datasets': apiError(403, 'forbidden', 'Bu projeye erisiminiz yok'),
    })
    expect(await screen.findByText(t('errors.forbidden'))).toBeInTheDocument()
    expect(screen.getByText('Bu projeye erisiminiz yok')).toBeInTheDocument()
    expect(screen.queryByText(t('errors.unknown'))).toBeNull()
  })
})
