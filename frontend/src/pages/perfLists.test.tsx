import { screen, waitFor, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { beforeEach, describe, expect, it } from 'vitest'
import RegistryPage from './RegistryPage'
import SettingsPage from './SettingsPage'
import i18n from '@/i18n'
import { renderWithProviders } from '@/test/utils'
import { PROJECT_ID, page, stubApi } from '@/components/domain/lifecycle.testing'
import { useAuthStore } from '@/store/auth'
import { useUiStore } from '@/store/ui'

/**
 * Counts and lists come FROM THE SERVER: the client does not count only the page
 * it sees, and does not take a list cut at the server default (50) as complete.
 */

const t = (key: string, options?: Record<string, unknown>) => i18n.t(key, options)

function signInAsAdmin(): void {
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
}

const user = (index: number) => ({
  id: `u${index}`,
  email: `kisi${index}@example.com`,
  display_name: `Kisi ${index}`,
  is_active: true,
  last_login_at: null,
  roles: ['viewer'],
})

describe('Settings: user list', () => {
  beforeEach(() => signInAsAdmin())

  it('paginated on the server; the 51st user can be reached', async () => {
    const { calls } = stubApi({
      '/v1/users': (call: { query: URLSearchParams }) => {
        const limit = Number(call.query.get('limit'))
        const offset = Number(call.query.get('offset'))
        const items = Array.from({ length: Math.min(limit, 60 - offset) }, (_, i) =>
          user(offset + i + 1),
        )
        return { items, total: 60, limit, offset }
      },
    })
    renderWithProviders(<SettingsPage />)

    expect(await screen.findByText('kisi1@example.com')).toBeInTheDocument()
    const first = calls.find((call) => call.path === '/v1/users')!
    expect(first.query.get('limit')).toBe('10')
    expect(first.query.get('offset')).toBe('0')

    const pager = screen.getAllByRole('navigation', { name: t('app.page') }).at(-1)!
    // Go to the last page: 51-60 (they never showed before).
    await userEvent.click(within(pager).getByRole('button', { name: t('app.lastPage') }))
    expect(await screen.findByText('kisi60@example.com')).toBeInTheDocument()
    expect(
      calls.some((call) => call.path === '/v1/users' && call.query.get('offset') === '50'),
    ).toBe(true)
  })
})

describe('Registry: summary cards', () => {
  beforeEach(() => {
    signInAsAdmin()
    useUiStore.setState({ activeProjectId: PROJECT_ID })
  })

  it('promotion and demo counts come from the server total, not from the page', async () => {
    const draft = (index: number, isMock: boolean) => ({
      id: `mv${index}`,
      fine_tuned_model_id: 'm1',
      version_no: index,
      source_run_id: null,
      source_checkpoint_id: null,
      status: 'draft',
      metrics_snapshot_json: {},
      primary_metric: null,
      is_mock: isMock,
      promoted_at: null,
      notes: null,
      created_at: '2026-09-22T10:00:00Z',
      model_name: `model-${index}`,
      base_model_name: null,
      base_model_license: null,
    })
    stubApi({
      '/v1/model-versions': (call: { query: URLSearchParams }) => {
        if (call.query.getAll('status').includes('promoted')) {
          return {
            items: [{ ...draft(99, false), status: 'promoted', model_name: 'terfi-model' }],
            total: 31,
            limit: 1,
            offset: 0,
          }
        }
        if (call.query.get('limit') === '1') {
          const withMock = call.query.get('include_mock') === 'true'
          return { ...page([]), total: withMock ? 120 : 100 }
        }
        // Visible page: 25 drafts, none promoted, none demo.
        return {
          items: Array.from({ length: 25 }, (_, i) => draft(i + 1, false)),
          total: 120,
          limit: 25,
          offset: 0,
        }
      },
    })
    renderWithProviders(<RegistryPage />)

    const promoted = (
      await screen.findByText(t('models.statuses.promoted'), {
        selector: '*',
      })
    ).closest('div')!.parentElement!
    await waitFor(() => expect(promoted).toHaveTextContent('31'))
    expect(promoted).toHaveTextContent('terfi-model')
    const demo = screen.getByText(t('app.demoBadge')).closest('div')!.parentElement!
    await waitFor(() => expect(demo).toHaveTextContent('20'))
  })
})
