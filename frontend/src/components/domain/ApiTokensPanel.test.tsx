import { fireEvent, screen, waitFor, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { ApiTokensPanel } from './ApiTokensPanel'
import { apiError, stubApi, type RecordedCall } from './lifecycle.testing'
import { useToastStore } from '@/components/ui/feedback'
import i18n from '@/i18n'
import type { ApiTokenInfo, User } from '@/lib/types'
import { useAuthStore } from '@/store/auth'
import { renderWithProviders } from '@/test/utils'

const t = (key: string, options?: Record<string, unknown>) => i18n.t(key, options)

const RESEARCHER = {
  id: 'u-researcher',
  email: 'arastirmaci@example.com',
  display_name: 'Arastirmaci',
  is_active: true,
  last_login_at: null,
  roles: ['researcher'],
} as User

const SCOPES = {
  scopes: [
    { key: 'read', description: 'Okuma' },
    { key: 'training:write', description: 'Egitim' },
  ],
  max_lifetime_days: 180,
}

function token(overrides: Partial<ApiTokenInfo> = {}): ApiTokenInfo {
  return {
    id: 't1',
    name: 'gitlab-ci',
    prefix: 'akt_ab12cd34',
    scopes: ['read'],
    created_at: '2026-10-01T10:00:00Z',
    expires_at: '2026-12-30T10:00:00Z',
    last_used_at: null,
    revoked_at: null,
    active: true,
    ...overrides,
  } as ApiTokenInfo
}

function mount(tokens: ApiTokenInfo[], routes: Record<string, unknown> = {}) {
  const api = stubApi({
    'GET /v1/api-tokens': () => tokens,
    'GET /v1/api-tokens/scopes': SCOPES,
    ...routes,
  })
  renderWithProviders(<ApiTokensPanel />)
  return api
}

const lastToast = () => useToastStore.getState().toasts.at(-1)

describe('ApiTokensPanel: create, copy and revoke', () => {
  beforeEach(() => {
    vi.unstubAllGlobals()
    useToastStore.setState({ toasts: [] })
    useAuthStore.setState({ user: RESEARCHER, isReady: true })
  })
  afterEach(() => {
    Object.defineProperty(navigator, 'clipboard', { value: undefined, configurable: true })
  })

  it('a token is created with the chosen scope and lifetime; the one-time token is copied', async () => {
    const writeText = vi.fn(async () => undefined)
    Object.defineProperty(navigator, 'clipboard', { value: { writeText }, configurable: true })
    const tokens: ApiTokenInfo[] = []
    const { calls } = mount(tokens, {
      'POST /v1/api-tokens': (call: RecordedCall) => {
        const body = call.body as { name: string; scopes: string[] }
        const created = token({ id: 't9', name: body.name, scopes: body.scopes })
        tokens.push(created)
        return { ...created, token: 'akt_ab12cd34_gizli' }
      },
    })
    await userEvent.click(
      await screen.findByRole('button', { name: t('enterprise.tokens.create') }),
    )
    const dialog = await screen.findByRole('dialog', { name: t('enterprise.tokens.create') })
    await userEvent.type(within(dialog).getByLabelText(`${t('enterprise.tokens.name')}*`), 'ci')
    await userEvent.click(await within(dialog).findByRole('switch', { name: /^training:write/ }))
    await userEvent.click(within(dialog).getByRole('switch', { name: /^read/ }))
    fireEvent.change(
      within(dialog).getByRole('spinbutton', { name: t('enterprise.tokens.lifetime') }),
      { target: { value: '30' } },
    )
    await userEvent.click(within(dialog).getByRole('button', { name: t('app.create') }))

    const created = await screen.findByRole('dialog', {
      name: t('enterprise.tokens.createdTitle'),
    })
    expect(calls.find((call) => call.method === 'POST')?.body).toEqual({
      name: 'ci',
      scopes: ['training:write'],
      lifetime_days: 30,
    })
    expect(within(created).getByText('akt_ab12cd34_gizli')).toBeInTheDocument()
    await userEvent.click(within(created).getByRole('button', { name: t('app.copy') }))
    expect(writeText).toHaveBeenCalledWith('akt_ab12cd34_gizli')
    expect(lastToast()).toMatchObject({ tone: 'ok', title: t('app.copied') })

    // When the dialog closes the token does not stay in memory; the list shows only the prefix.
    await userEvent.click(within(created).getByRole('button', { name: t('app.close') }))
    expect(screen.queryByText('akt_ab12cd34_gizli')).toBeNull()
    expect(await screen.findByText('training:write')).toBeInTheDocument()
  })

  it('if copying fails it does not say "copied" and shows a warning', async () => {
    Object.defineProperty(navigator, 'clipboard', { value: undefined, configurable: true })
    Object.defineProperty(document, 'execCommand', { value: () => false, configurable: true })
    mount([], {
      'POST /v1/api-tokens': { ...token(), token: 'akt_ab12cd34_gizli' },
    })
    await userEvent.click(
      await screen.findByRole('button', { name: t('enterprise.tokens.create') }),
    )
    const dialog = await screen.findByRole('dialog')
    await userEvent.type(within(dialog).getByLabelText(`${t('enterprise.tokens.name')}*`), 'ci')
    await userEvent.click(within(dialog).getByRole('button', { name: t('app.create') }))
    const created = await screen.findByRole('dialog', {
      name: t('enterprise.tokens.createdTitle'),
    })
    await userEvent.click(within(created).getByRole('button', { name: t('app.copy') }))
    await waitFor(() =>
      expect(lastToast()).toMatchObject({ tone: 'warn', title: t('app.copyFailed') }),
    )
  })

  it('a create rejection is shown in the dialog; nothing can be created without a scope', async () => {
    mount([], {
      'POST /v1/api-tokens': apiError(409, 'token_limit_for_test', 'En fazla 10 token.'),
    })
    await userEvent.click(
      await screen.findByRole('button', { name: t('enterprise.tokens.create') }),
    )
    const dialog = await screen.findByRole('dialog')
    await userEvent.type(within(dialog).getByLabelText(`${t('enterprise.tokens.name')}*`), 'ci')
    const create = within(dialog).getByRole('button', { name: t('app.create') })
    await userEvent.click(await within(dialog).findByRole('switch', { name: /^read/ }))
    expect(create).toBeDisabled()
    await userEvent.click(within(dialog).getByRole('switch', { name: /^read/ }))
    await userEvent.click(create)
    expect(await within(dialog).findByText('En fazla 10 token.')).toBeInTheDocument()
    expect(within(dialog).getByLabelText(`${t('enterprise.tokens.name')}*`)).toHaveValue('ci')
  })

  it('a read-only account can only choose the read scope', async () => {
    useAuthStore.setState({ user: { ...RESEARCHER, roles: ['viewer'] } as User })
    mount([])
    await userEvent.click(
      await screen.findByRole('button', { name: t('enterprise.tokens.create') }),
    )
    const dialog = await screen.findByRole('dialog')
    const write = await within(dialog).findByRole('switch', { name: /^training:write/ })
    expect(write).toBeDisabled()
    expect(within(dialog).getByText(t('enterprise.tokens.viewerLimited'))).toBeInTheDocument()
    expect(within(dialog).getByRole('switch', { name: /^read/ })).toBeEnabled()
  })

  it('cancelling the revoke dialog keeps the token active', async () => {
    const { calls } = mount([token()])
    await userEvent.click(
      await screen.findByRole('button', { name: t('enterprise.tokens.revoke') }),
    )
    const dialog = await screen.findByRole('dialog')
    await userEvent.click(within(dialog).getByRole('button', { name: t('app.cancel') }))
    expect(screen.queryByRole('dialog')).toBeNull()
    expect(calls.some((call) => call.path.endsWith('/revoke'))).toBe(false)
    expect(screen.getByText(t('enterprise.tokens.active'))).toBeInTheDocument()
  })

  it('row states; an active token is revoked by typing its name, a rejection is reported', async () => {
    const tokens = [
      token(),
      token({ id: 't2', name: 'eski', active: false, revoked_at: '2026-10-02T10:00:00Z' }),
      token({ id: 't3', name: 'suresi-dolan', active: false }),
    ]
    let refuse = true
    const { calls } = mount(tokens, {
      'POST /v1/api-tokens/t1/revoke': () => {
        if (refuse) return apiError(409, 'token_in_use_for_test', 'Token su an kullaniliyor.')
        tokens[0] = { ...tokens[0]!, active: false, revoked_at: '2026-10-25T10:00:00Z' }
        return tokens[0]
      },
    })
    const active = (await screen.findByText('gitlab-ci')).closest('tr')!
    expect(within(active).getByText(t('enterprise.tokens.active'))).toBeInTheDocument()
    expect(within(active).getByText(t('enterprise.tokens.never'))).toBeInTheDocument()
    const revoked = screen.getByText('eski').closest('tr')!
    expect(within(revoked).getByText(t('enterprise.tokens.revokedState'))).toBeInTheDocument()
    expect(within(revoked).queryByRole('button')).toBeNull()
    const expired = screen.getByText('suresi-dolan').closest('tr')!
    expect(within(expired).getByText(t('enterprise.tokens.expired'))).toBeInTheDocument()

    await userEvent.click(
      within(active).getByRole('button', { name: t('enterprise.tokens.revoke') }),
    )
    const dialog = await screen.findByRole('dialog', { name: t('enterprise.tokens.revoke') })
    await userEvent.type(within(dialog).getByRole('textbox'), 'gitlab-ci')
    const confirm = within(dialog).getByRole('button', { name: t('app.confirm') })
    await userEvent.click(confirm)
    await waitFor(() =>
      expect(lastToast()).toMatchObject({ tone: 'danger', title: 'Token su an kullaniliyor.' }),
    )
    expect(screen.getByRole('dialog', { name: t('enterprise.tokens.revoke') })).toBeInTheDocument()

    refuse = false
    await userEvent.click(confirm)
    await waitFor(() =>
      expect(lastToast()).toMatchObject({ tone: 'ok', title: t('enterprise.tokens.revoked') }),
    )
    expect(calls.filter((call) => call.path === '/v1/api-tokens/t1/revoke').at(-1)?.body).toEqual({
      confirm_name: 'gitlab-ci',
    })
    expect(screen.queryByRole('dialog')).toBeNull()
    await waitFor(() =>
      expect(
        within(screen.getByText('gitlab-ci').closest('tr')!).getByText(
          t('enterprise.tokens.revokedState'),
        ),
      ).toBeInTheDocument(),
    )
  })
})
