import { screen, waitFor, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { Route, Routes } from 'react-router-dom'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import RegistryPage from './RegistryPage'
import i18n from '@/i18n'
import { findRawKeys } from '@/test/rawKeys'
import { renderWithProviders } from '@/test/utils'
import {
  PROJECT_ID,
  apiError,
  makeVersion,
  page,
  signInAsResearcher,
  stubApi,
  type RecordedCall,
} from '@/components/domain/lifecycle.testing'
import { useUiStore } from '@/store/ui'

const t = (key: string, options?: Record<string, unknown>) => i18n.t(key, options)

const REAL = makeVersion({ id: 'ver-real', model_name: 'log-siniflandirici', version_no: 3 })
const DEMO = makeVersion({
  id: 'ver-demo',
  model_name: 'demo-model',
  version_no: 1,
  is_mock: true,
  base_model_name: 'Demo Base',
})

/** List requests: those with limit=1 are the count requests of the summary cards. */
function listCalls(calls: RecordedCall[]): RecordedCall[] {
  return calls.filter(
    (call) => call.path === '/v1/model-versions' && call.query.get('limit') !== '1',
  )
}

function mount() {
  return renderWithProviders(
    <Routes>
      <Route path="/app/registry" element={<RegistryPage />} />
      <Route path="/app/models/versions/:id" element={<p>versiyon sayfasi</p>} />
    </Routes>,
    { route: '/app/registry' },
  )
}

describe('Model registry', () => {
  beforeEach(() => {
    signInAsResearcher()
    useUiStore.setState({ activeProjectId: PROJECT_ID })
  })
  afterEach(() => {
    useUiStore.setState({ activeProjectId: null })
    vi.unstubAllGlobals()
  })

  it('the state filter and the demo switch go to the server; a demo record is marked', async () => {
    const { calls } = stubApi({
      '/v1/model-versions': ({ query }: RecordedCall) => {
        const items = query.get('include_mock') === 'false' ? [REAL] : [REAL, DEMO]
        const status = query.getAll('status')
        return page(status.length ? items.filter((row) => status.includes(row.status)) : items)
      },
    })
    mount()
    const demoRow = (await screen.findByText('demo-model')).closest('tr')!
    expect(within(demoRow).getByText(t('app.demoBadge'))).toHaveAttribute(
      'title',
      t('app.demoTooltip'),
    )
    expect(findRawKeys()).toEqual([])

    await userEvent.click(screen.getByRole('button', { name: t('registry.filterStatus') }))
    await userEvent.click(
      await screen.findByRole('option', { name: t('models.statuses.validated') }),
    )
    await waitFor(() =>
      expect(listCalls(calls).at(-1)?.query.getAll('status')).toEqual(['validated']),
    )
    expect(listCalls(calls).at(-1)?.query.get('offset')).toBe('0')
    expect(await screen.findByText(t('registry.emptyTitle'))).toBeInTheDocument()

    await userEvent.click(screen.getByRole('button', { name: t('registry.filterStatus') }))
    await userEvent.click(await screen.findByRole('option', { name: t('app.all') }))
    const toggle = screen.getByRole('switch', { name: t('registry.includeMock') })
    expect(toggle).toHaveAttribute('aria-checked', 'true')
    await userEvent.click(toggle)
    expect(toggle).toHaveAttribute('aria-checked', 'false')
    await waitFor(() => expect(listCalls(calls).at(-1)?.query.get('include_mock')).toBe('false'))
    expect(listCalls(calls).at(-1)?.query.getAll('status')).toEqual([])
    await waitFor(() => expect(screen.queryByText('demo-model')).toBeNull())
    expect(screen.getByText('log-siniflandirici')).toBeInTheDocument()
  })

  it('clicking a row opens the version page', async () => {
    stubApi({ '/v1/model-versions': page([REAL, DEMO]) })
    mount()
    await userEvent.click(await screen.findByText('Demo Base'))
    expect(await screen.findByText('versiyon sayfasi')).toBeInTheDocument()
  })

  it('if the list fails to load, retry repeats the same request', async () => {
    let fail = true
    const { calls } = stubApi({
      '/v1/model-versions': () =>
        fail ? apiError(503, 'registry_down', 'Kayit servisi yanit vermiyor.') : page([REAL]),
    })
    mount()
    const retry = await screen.findByRole('button', { name: t('app.retry') })
    expect(screen.getByText('Kayit servisi yanit vermiyor.')).toBeInTheDocument()
    const before = listCalls(calls).length
    fail = false
    await userEvent.click(retry)
    expect(await screen.findByText('log-siniflandirici')).toBeInTheDocument()
    expect(listCalls(calls).length).toBeGreaterThan(before)
  })
})
