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

describe('API token paneli', () => {
  beforeEach(() => {
    vi.unstubAllGlobals()
    signIn(RESEARCHER)
  })

  it('token olusturulunca YALNIZCA bir kez gosterir', async () => {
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

describe('iki kisi kurali', () => {
  beforeEach(() => {
    vi.unstubAllGlobals()
    vi.stubGlobal('fetch', mockApi({}))
  })

  it('istek sahibine onay dugmesi GOSTERILMEZ, yalnizca iptal', () => {
    signIn(RESEARCHER)
    renderWithProviders(<PendingApproval item={REQUEST} />)
    expect(screen.queryByRole('button', { name: /^approve$/i })).not.toBeInTheDocument()
    expect(screen.getByRole('button', { name: /cancel request/i })).toBeInTheDocument()
  })

  it('onaylayici rolu karar verir; ret gerekce ister', async () => {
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

  it('onaylayici Hub yayinini onaylayamaz, reddedebilir (`export:publish` yok)', () => {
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

  it('bakimci Hub yayinini onaylar', () => {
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

  it('katkici istek acar ama karar dugmesi gormez (`model:approve` yok)', () => {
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

  it('izleyici rolune karar dugmesi gosterilmez', () => {
    signIn({ ...RESEARCHER, id: 'u-viewer', roles: ['viewer'] } as User)
    renderWithProviders(<PendingApproval item={REQUEST} />)
    expect(screen.queryByRole('button', { name: /^approve$/i })).not.toBeInTheDocument()
    expect(screen.queryByRole('button', { name: /^reject$/i })).not.toBeInTheDocument()
  })
})

describe('kurumsal giris', () => {
  beforeEach(() => {
    vi.unstubAllGlobals()
    localStorage.clear()
    signIn(null)
  })

  it('SSO kapaliyken dugme gorunmez', async () => {
    vi.stubGlobal(
      'fetch',
      mockApi({ '/v1/auth/oidc/config': { enabled: false, provider_name: 'Kurum' } }),
    )
    renderWithProviders(<LoginPage />, { route: '/login' })
    await screen.findByRole('button', { name: /^sign in$/i })
    expect(screen.queryByRole('button', { name: /with kurum/i })).not.toBeInTheDocument()
  })

  it('SSO aciksa saglayici adiyla dugme gorunur', async () => {
    vi.stubGlobal(
      'fetch',
      mockApi({ '/v1/auth/oidc/config': { enabled: true, provider_name: 'Kurum' } }),
    )
    renderWithProviders(<LoginPage />, { route: '/login' })
    expect(await screen.findByRole('button', { name: /sign in with kurum/i })).toBeInTheDocument()
  })

  it('devir kodu BIR kez token ile degistirilir', async () => {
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

  it('SSO hatasi kullaniciya kendi diliyle anlatilir', async () => {
    vi.stubGlobal(
      'fetch',
      mockApi({ '/v1/auth/oidc/config': { enabled: true, provider_name: 'Kurum' } }),
    )
    renderWithProviders(<LoginPage />, { route: '/login?sso_error=oidc_local_account_exists' })
    expect(await screen.findByText(/not linked automatically/i)).toBeInTheDocument()
  })
})
