import { screen, waitFor } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { beforeEach, describe, expect, it, vi } from 'vitest'
import LoginPage from '@/pages/LoginPage'
import { useAuthStore } from '@/store/auth'
import type { ApprovalRequest, User } from '@/lib/types'
import { mockApi, renderWithProviders } from '@/test/utils'
import { ApiTokensPanel } from './ApiTokensPanel'
import { PendingApproval } from './ApprovalBanner'

const RESEARCHER: User = {
  id: 'u-researcher',
  email: 'arastirmaci@example.com',
  display_name: 'Arastirmaci',
  is_active: true,
  last_login_at: null,
  roles: ['researcher'],
} as User

const SECRET_TOKEN = 'akt_ab12cd34_bir-kez-gorunen-gizli-deger'

function signIn(user: User | null) {
  useAuthStore.setState({ user, isReady: true })
}

describe('API token panel', () => {
  beforeEach(() => {
    vi.unstubAllGlobals()
    signIn(RESEARCHER)
  })

  it('shows the token ONLY ONCE after creation', async () => {
    const tokens: unknown[] = []
    vi.stubGlobal(
      'fetch',
      mockApi({
        '/v1/api-tokens/scopes': {
          scopes: [
            { key: 'read', description: 'Okuma' },
            { key: 'training:write', description: 'Egitim' },
          ],
          max_lifetime_days: 365,
        },
        '/v1/api-tokens': (body: unknown) => {
          if (!body) return tokens
          const created = {
            id: 't1',
            name: 'ci',
            prefix: 'akt_ab12cd34',
            scopes: ['read'],
            created_at: null,
            expires_at: '2026-12-01T00:00:00Z',
            last_used_at: null,
            revoked_at: null,
            active: true,
          }
          tokens.push(created)
          return { ...created, token: SECRET_TOKEN }
        },
      }),
    )
    const user = userEvent.setup()
    renderWithProviders(<ApiTokensPanel />)

    await user.click(await screen.findByRole('button', { name: /create token/i }))
    await user.type(screen.getByLabelText(/^name/i), 'ci')
    await user.click(screen.getByRole('button', { name: /^create$/i }))

    expect(await screen.findByText(SECRET_TOKEN)).toBeInTheDocument()
    await user.click(screen.getByRole('button', { name: /i saved it/i }))

    // The list only shows the prefix; the token never appears anywhere again.
    await waitFor(() => expect(screen.queryByText(SECRET_TOKEN)).not.toBeInTheDocument())
    expect(await screen.findByText(/akt_ab12cd34/)).toBeInTheDocument()
  })
})

const REQUEST: ApprovalRequest = {
  id: 'a1',
  project_id: 'p1',
  action: 'model_version.promote',
  object_type: 'model_version',
  object_id: 'v1',
  payload: { override_reason: null, config: {} },
  status: 'pending',
  requested_by: 'arastirmaci@example.com',
  requested_by_id: RESEARCHER.id,
  decided_by: null,
  decided_at: null,
  decision_note: null,
  result: {},
  created_at: '2026-09-24T00:00:00Z',
}

describe('two-person rule', () => {
  beforeEach(() => {
    vi.unstubAllGlobals()
    vi.stubGlobal('fetch', mockApi({}))
  })

  it('the requester is NOT shown the approve button, only cancel', () => {
    signIn(RESEARCHER)
    renderWithProviders(<PendingApproval item={REQUEST} />)
    expect(screen.queryByRole('button', { name: /^approve$/i })).not.toBeInTheDocument()
    expect(screen.getByRole('button', { name: /cancel request/i })).toBeInTheDocument()
  })

  it('the approver role decides; a rejection needs a reason', async () => {
    signIn({
      ...RESEARCHER,
      id: 'u-other',
      email: 'diger@example.com',
      permissions: {
        global: [],
        all_projects: [],
        projects: { p1: ['project:read', 'model:approve'] },
        read_only: false,
      },
    })
    const user = userEvent.setup()
    renderWithProviders(<PendingApproval item={REQUEST} />)

    expect(screen.getByRole('button', { name: /^approve$/i })).toBeInTheDocument()
    await user.click(screen.getByRole('button', { name: /^reject$/i }))
    const confirm = screen.getAllByRole('button', { name: /^reject$/i }).at(-1)!
    expect(confirm).toBeDisabled()
    await user.type(screen.getByRole('textbox'), 'Dosyada egitim verisi kaynagi eksik.')
    expect(confirm).toBeEnabled()
  })

  it('an approver cannot approve a Hub publish but can reject it (no `export:publish`)', () => {
    signIn({
      ...RESEARCHER,
      id: 'u-approver',
      permissions: {
        global: [],
        all_projects: [],
        projects: { p1: ['project:read', 'model:approve'] },
        read_only: false,
      },
    })
    renderWithProviders(<PendingApproval item={{ ...REQUEST, action: 'model_version.publish' }} />)
    expect(screen.queryByRole('button', { name: /^approve$/i })).not.toBeInTheDocument()
    expect(screen.getByRole('button', { name: /^reject$/i })).toBeInTheDocument()
    expect(screen.getByText(/only someone with publish permission/i)).toBeInTheDocument()
  })

  it('a maintainer approves a Hub publish', () => {
    signIn({
      ...RESEARCHER,
      id: 'u-maintainer',
      permissions: {
        global: [],
        all_projects: [],
        projects: { p1: ['project:read', 'model:approve', 'export:publish'] },
        read_only: false,
      },
    })
    renderWithProviders(<PendingApproval item={{ ...REQUEST, action: 'model_version.publish' }} />)
    expect(screen.getByRole('button', { name: /^approve$/i })).toBeInTheDocument()
  })

  it('a contributor opens a request but sees no decision buttons (no `model:approve`)', () => {
    signIn({
      ...RESEARCHER,
      id: 'u-contributor',
      permissions: {
        global: ['projects:create'],
        all_projects: [],
        projects: { p1: ['project:read', 'model:write', 'training:run'] },
        read_only: false,
      },
    })
    renderWithProviders(<PendingApproval item={REQUEST} />)
    expect(screen.queryByRole('button', { name: /^approve$/i })).not.toBeInTheDocument()
    expect(screen.queryByRole('button', { name: /^reject$/i })).not.toBeInTheDocument()
  })

  it('the viewer role is not shown decision buttons', () => {
    signIn({ ...RESEARCHER, id: 'u-viewer', roles: ['viewer'] } as User)
    renderWithProviders(<PendingApproval item={REQUEST} />)
    expect(screen.queryByRole('button', { name: /^approve$/i })).not.toBeInTheDocument()
    expect(screen.queryByRole('button', { name: /^reject$/i })).not.toBeInTheDocument()
  })
})

describe('enterprise sign-in', () => {
  beforeEach(() => {
    vi.unstubAllGlobals()
    localStorage.clear()
    signIn(null)
  })

  it('the button is hidden while SSO is off', async () => {
    vi.stubGlobal(
      'fetch',
      mockApi({ '/v1/auth/oidc/config': { enabled: false, provider_name: 'Kurum' } }),
    )
    renderWithProviders(<LoginPage />, { route: '/login' })
    await screen.findByRole('button', { name: /^sign in$/i })
    expect(screen.queryByRole('button', { name: /with kurum/i })).not.toBeInTheDocument()
  })

  it('when SSO is on the button shows the provider name', async () => {
    vi.stubGlobal(
      'fetch',
      mockApi({ '/v1/auth/oidc/config': { enabled: true, provider_name: 'Kurum' } }),
    )
    renderWithProviders(<LoginPage />, { route: '/login' })
    expect(await screen.findByRole('button', { name: /sign in with kurum/i })).toBeInTheDocument()
  })

  it('an SSO provider without a configured name gets the localized default name', async () => {
    vi.stubGlobal(
      'fetch',
      mockApi({ '/v1/auth/oidc/config': { enabled: true, provider_name: '' } }),
    )
    renderWithProviders(<LoginPage />, { route: '/login' })
    expect(
      await screen.findByRole('button', { name: /sign in with corporate sso/i }),
    ).toBeInTheDocument()
  })

  it('the handoff code is exchanged for a token ONCE', async () => {
    const exchanged: unknown[] = []
    vi.stubGlobal(
      'fetch',
      mockApi({
        '/v1/auth/oidc/config': { enabled: true, provider_name: 'Kurum' },
        '/v1/auth/oidc/exchange': (body: unknown) => {
          exchanged.push(body)
          return {
            access_token: 'erisim',
            refresh_token: 'yenileme',
            token_type: 'bearer',
            user: RESEARCHER,
          }
        },
      }),
    )
    renderWithProviders(<LoginPage />, { route: '/login?sso=tek-kullanimlik' })
    await waitFor(() => expect(exchanged).toEqual([{ code: 'tek-kullanimlik' }]))
    await waitFor(() => expect(useAuthStore.getState().user?.email).toBe(RESEARCHER.email))
    expect(localStorage.getItem('akort.access_token')).toBe('erisim')
  })

  it('an SSO error is explained to the user in their own language', async () => {
    vi.stubGlobal(
      'fetch',
      mockApi({ '/v1/auth/oidc/config': { enabled: true, provider_name: 'Kurum' } }),
    )
    renderWithProviders(<LoginPage />, { route: '/login?sso_error=oidc_local_account_exists' })
    expect(await screen.findByText(/not linked automatically/i)).toBeInTheDocument()
  })
})
