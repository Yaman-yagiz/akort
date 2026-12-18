import { screen, waitFor, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import SettingsPage from './SettingsPage'
import { apiError, stubApi, type RecordedCall } from '@/components/domain/lifecycle.testing'
import { useToastStore } from '@/components/ui/feedback'
import i18n from '@/i18n'
import type { User } from '@/lib/types'
import { useAuthStore } from '@/store/auth'
import { useUiStore } from '@/store/ui'
import { renderWithProviders } from '@/test/utils'

const t = (key: string, options?: Record<string, unknown>) => i18n.t(key, options)

const ADMIN: User = {
  id: 'u-admin',
  email: 'admin@example.com',
  display_name: 'Admin',
  is_active: true,
  last_login_at: null,
  roles: ['admin'],
}

const AYSE = {
  id: 'u2',
  email: 'ayse@example.com',
  display_name: 'Ayse',
  is_active: true,
  last_login_at: null,
  roles: ['researcher'],
  auth_provider: 'local',
  mfa_enabled: true,
} as User

const CAN = {
  id: 'u3',
  email: 'can@example.com',
  display_name: 'Can',
  is_active: false,
  last_login_at: null,
  roles: ['viewer'],
  auth_provider: 'oidc',
  mfa_enabled: false,
} as User

const INFRASTRUCTURE = {
  nodes: [
    { id: 'n1', heartbeat_stale: true, gpu_model: 'GTX 1080' },
    { id: 'n2', heartbeat_stale: false, gpu_model: 'RTX 4060 Laptop' },
  ],
  compute_provider: 'local-process',
  gpu_concurrency: 1,
  queues: {},
  active_job: null,
}

/** User list that mimics server pagination. */
function settingsApi(users: User[], routes: Record<string, unknown> = {}) {
  return stubApi({
    'GET /v1/users': (call: RecordedCall) => {
      const limit = Number(call.query.get('limit') ?? 10)
      const offset = Number(call.query.get('offset') ?? 0)
      return { items: users.slice(offset, offset + limit), total: users.length, limit, offset }
    },
    'GET /v1/infrastructure': INFRASTRUCTURE,
    ...routes,
  })
}

const userQueries = (calls: RecordedCall[]) =>
  calls.filter((call) => call.method === 'GET' && call.path === '/v1/users')
const lastToast = () => useToastStore.getState().toasts.at(-1)
const rowOf = async (email: string) =>
  (await screen.findByRole('cell', { name: email })).closest('tr')!

describe('SettingsPage', () => {
  beforeEach(() => {
    vi.unstubAllGlobals()
    useToastStore.setState({ toasts: [] })
    useAuthStore.setState({ user: ADMIN, isReady: true })
  })
  afterEach(() => {
    useUiStore.setState({ theme: 'dark', density: 'comfortable' })
    localStorage.removeItem('akort.access_token')
    localStorage.removeItem('akort.refresh_token')
  })

  it('shows the app version from package.json, not a hand-written number', async () => {
    const { version } = (await import('../../package.json')).default
    settingsApi([ADMIN])
    renderWithProviders(<SettingsPage />)
    expect(await screen.findByText(version)).toBeInTheDocument()
    expect(version).toMatch(/^\d+\.\d+\.\d+/)
  })

  it.each([
    [true, true],
    [false, false],
  ])(
    'the API documentation link is shown only when the docs are on (/health api_docs=%s)',
    async (apiDocs, linked) => {
      settingsApi([ADMIN], { 'GET /health': { status: 'ok', app: 'Akort', api_docs: apiDocs } })
      renderWithProviders(<SettingsPage />)
      if (linked) {
        expect(await screen.findByRole('link', { name: '/api/docs' })).toHaveAttribute(
          'href',
          '/api/docs',
        )
      } else {
        expect(await screen.findByText(t('settings.apiDocsDisabled'))).toBeInTheDocument()
        expect(screen.queryByRole('link', { name: '/api/docs' })).toBeNull()
      }
    },
  )

  it('the password changes: save is disabled for a short password; the new tokens are stored and a notification appears', async () => {
    const { calls } = settingsApi([ADMIN], {
      'POST /v1/auth/change-password': {
        access_token: 'yeni-erisim',
        refresh_token: 'yeni-yenileme',
        token_type: 'bearer',
        expires_in: 900,
      },
    })
    renderWithProviders(<SettingsPage />)
    await userEvent.click(screen.getByRole('button', { name: t('auth.changePassword') }))
    const dialog = await screen.findByRole('dialog', { name: t('auth.changePassword') })
    await userEvent.type(within(dialog).getByLabelText(`${t('auth.currentPassword')}*`), 'eski-1')
    await userEvent.type(within(dialog).getByLabelText(`${t('auth.newPassword')}*`), 'kisa')
    const save = within(dialog).getByRole('button', { name: t('app.save') })
    expect(save).toBeDisabled()
    await userEvent.type(within(dialog).getByLabelText(`${t('auth.newPassword')}*`), '-ama-uzun')
    await userEvent.click(save)

    await waitFor(() =>
      expect(lastToast()).toMatchObject({
        tone: 'ok',
        title: t('auth.passwordChanged'),
        description: t('auth.otherSessionsClosed'),
      }),
    )
    expect(calls.find((call) => call.path === '/v1/auth/change-password')?.body).toEqual({
      current_password: 'eski-1',
      new_password: 'kisa-ama-uzun',
    })
    // The server closes all sessions; this session continues with new tokens.
    expect(localStorage.getItem('akort.access_token')).toBe('yeni-erisim')
    expect(screen.queryByRole('dialog')).toBeNull()
  })

  it('a password rejection shows in its own dialog; it is cleared on close and not carried to the user dialog', async () => {
    settingsApi([ADMIN], {
      'POST /v1/auth/change-password': apiError(400, 'wrong_password_for_test', 'Parola yanlis.'),
    })
    renderWithProviders(<SettingsPage />)
    await userEvent.click(screen.getByRole('button', { name: t('auth.changePassword') }))
    const dialog = await screen.findByRole('dialog')
    await userEvent.type(within(dialog).getByLabelText(`${t('auth.currentPassword')}*`), 'yanlis')
    await userEvent.type(within(dialog).getByLabelText(`${t('auth.newPassword')}*`), 'yeni-parola')
    await userEvent.click(within(dialog).getByRole('button', { name: t('app.save') }))
    expect(await within(dialog).findByText('Parola yanlis.')).toBeInTheDocument()
    await userEvent.click(within(dialog).getByRole('button', { name: t('app.cancel') }))

    await userEvent.click(await screen.findByRole('button', { name: t('settings.createUser') }))
    const create = await screen.findByRole('dialog', { name: t('settings.createUser') })
    expect(within(create).queryByText('Parola yanlis.')).toBeNull()
    await userEvent.click(within(create).getByRole('button', { name: t('app.cancel') }))

    await userEvent.click(screen.getByRole('button', { name: t('auth.changePassword') }))
    expect(within(await screen.findByRole('dialog')).queryByText('Parola yanlis.')).toBeNull()
  })

  it('an admin creates a user: correct request body, a notification appears, the list refreshes', async () => {
    const users: User[] = [ADMIN]
    const { calls } = settingsApi(users, {
      'POST /v1/users': (call: RecordedCall) => {
        const body = call.body as { email: string; display_name: string; roles: string[] }
        const created = { ...AYSE, id: 'u9', ...body, mfa_enabled: false } as User
        users.push(created)
        return created
      },
    })
    renderWithProviders(<SettingsPage />)
    await userEvent.click(await screen.findByRole('button', { name: t('settings.createUser') }))
    const dialog = await screen.findByRole('dialog', { name: t('settings.createUser') })
    const create = within(dialog).getByRole('button', { name: t('app.create') })
    expect(create).toBeDisabled()

    await userEvent.type(within(dialog).getByLabelText(`${t('auth.email')}*`), 'yeni@example.com')
    await userEvent.type(within(dialog).getByLabelText(`${t('settings.displayName')}*`), 'Yeni')
    await userEvent.type(within(dialog).getByLabelText(`${t('auth.password')}*`), 'baslangic-1')
    await userEvent.click(
      within(dialog).getByRole('button', { name: new RegExp(`^${t('settings.roles')}`) }),
    )
    await userEvent.click(
      await screen.findByRole('option', { name: t('settings.roleNames.viewer') }),
    )
    const before = userQueries(calls).length
    await userEvent.click(create)

    await waitFor(() =>
      expect(lastToast()).toMatchObject({ tone: 'ok', title: t('settings.userCreated') }),
    )
    expect(calls.find((call) => call.method === 'POST' && call.path === '/v1/users')?.body).toEqual(
      {
        email: 'yeni@example.com',
        password: 'baslangic-1',
        display_name: 'Yeni',
        roles: ['viewer'],
      },
    )
    expect(screen.queryByRole('dialog')).toBeNull()
    const row = await rowOf('yeni@example.com')
    expect(within(row).getByText(t('settings.roleNames.viewer'))).toBeInTheDocument()
    expect(userQueries(calls).length).toBeGreaterThan(before)

    // After success the form opens empty.
    await userEvent.click(screen.getByRole('button', { name: t('settings.createUser') }))
    expect(
      within(await screen.findByRole('dialog')).getByLabelText(`${t('auth.email')}*`),
    ).toHaveValue('')
  })

  it('a user creation rejection shows in the dialog and the input is kept', async () => {
    settingsApi([ADMIN], {
      'POST /v1/users': apiError(409, 'user_exists_for_test', 'Bu e-posta zaten kayitli.'),
    })
    renderWithProviders(<SettingsPage />)
    await userEvent.click(await screen.findByRole('button', { name: t('settings.createUser') }))
    const dialog = await screen.findByRole('dialog')
    await userEvent.type(within(dialog).getByLabelText(`${t('auth.email')}*`), 'admin@example.com')
    await userEvent.type(within(dialog).getByLabelText(`${t('settings.displayName')}*`), 'Ikiz')
    await userEvent.type(within(dialog).getByLabelText(`${t('auth.password')}*`), 'baslangic-1')
    await userEvent.click(within(dialog).getByRole('button', { name: t('app.create') }))

    expect(await within(dialog).findByText('Bu e-posta zaten kayitli.')).toBeInTheDocument()
    expect(within(dialog).getByLabelText(`${t('auth.email')}*`)).toHaveValue('admin@example.com')
    expect(lastToast()).toBeUndefined()
  })

  it("rows show the role, active state and MFA status; no action buttons on one's own row", async () => {
    settingsApi([ADMIN, AYSE, CAN])
    renderWithProviders(<SettingsPage />)
    const self = await rowOf('admin@example.com')
    expect(within(self).queryByRole('button')).toBeNull()

    const ayse = await rowOf(AYSE.email)
    expect(within(ayse).getByText(t('settings.roleNames.researcher'))).toBeInTheDocument()
    expect(within(ayse).getByText(t('settings.mfa.on'))).toBeInTheDocument()
    expect(
      within(ayse).getByRole('button', { name: t('settings.mfa.adminReset') }),
    ).toBeInTheDocument()

    const can = await rowOf(CAN.email)
    expect(within(can).getByText(t('settings.mfa.ssoBadge'))).toBeInTheDocument()
    expect(within(can).getByText(t('app.no'))).toBeInTheDocument()
    // No reset button on an account without MFA.
    expect(within(can).queryByRole('button', { name: t('settings.mfa.adminReset') })).toBeNull()

    // System panel: the GPU of the node with a fresh heartbeat (not the first in the list).
    expect(await screen.findByText('RTX 4060 Laptop')).toBeInTheDocument()
    expect(screen.queryByText('GTX 1080')).toBeNull()
    expect(screen.getByText('local-process')).toBeInTheDocument()
  })

  it('user deletion: the email is typed, the DELETE body is sent; a rejection is reported, success refreshes the list', async () => {
    const users: User[] = [ADMIN, AYSE]
    let refuse = true
    const { calls } = settingsApi(users, {
      [`DELETE /v1/users/${AYSE.id}`]: () => {
        if (refuse) return apiError(409, 'user_owns_jobs_for_test', 'Kullanicinin isleri var.')
        users.splice(1, 1)
        return {}
      },
    })
    renderWithProviders(<SettingsPage />)
    await userEvent.click(
      within(await rowOf(AYSE.email)).getByRole('button', { name: t('settings.deleteUser') }),
    )
    const dialog = await screen.findByRole('dialog', { name: t('settings.deleteUser') })
    const confirm = within(dialog).getByRole('button', { name: t('app.confirm') })
    // The email is asked to be typed, not the display name.
    await userEvent.type(within(dialog).getByRole('textbox'), AYSE.display_name)
    expect(confirm).toBeDisabled()
    await userEvent.clear(within(dialog).getByRole('textbox'))
    await userEvent.type(within(dialog).getByRole('textbox'), AYSE.email)
    await userEvent.click(confirm)

    await waitFor(() =>
      expect(lastToast()).toMatchObject({ tone: 'danger', title: 'Kullanicinin isleri var.' }),
    )
    expect(screen.getByRole('dialog', { name: t('settings.deleteUser') })).toBeInTheDocument()

    refuse = false
    await userEvent.click(confirm)
    await waitFor(() =>
      expect(lastToast()).toMatchObject({ tone: 'ok', title: t('settings.userDeleted') }),
    )
    expect(calls.filter((call) => call.method === 'DELETE').at(-1)?.body).toEqual({
      confirm_name: AYSE.email,
    })
    expect(screen.queryByRole('dialog')).toBeNull()
    await waitFor(() => expect(screen.queryByText(AYSE.email)).toBeNull())
  })

  it('deleting the last user on the last page goes back to the previous page', async () => {
    const users: User[] = [
      ADMIN,
      ...Array.from(
        { length: 10 },
        (_, index) =>
          ({
            ...CAN,
            id: `k${index}`,
            email: `kisi${index}@example.com`,
            display_name: `K${index}`,
          }) as User,
      ),
    ]
    const { calls } = settingsApi(users, {
      'DELETE /v1/users/k9': () => {
        users.pop()
        return {}
      },
    })
    renderWithProviders(<SettingsPage />)
    await rowOf('admin@example.com')
    const pager = screen.getAllByRole('navigation', { name: t('app.page') }).at(-1)!
    await userEvent.click(within(pager).getAllByRole('button', { name: t('app.next') })[0]!)
    await userEvent.click(
      within(await rowOf('kisi9@example.com')).getByRole('button', {
        name: t('settings.deleteUser'),
      }),
    )
    const dialog = await screen.findByRole('dialog')
    await userEvent.type(within(dialog).getByRole('textbox'), 'kisi9@example.com')
    await userEvent.click(within(dialog).getByRole('button', { name: t('app.confirm') }))

    // It does not stay on an empty second page: the first page is requested again and shown.
    expect(await rowOf('admin@example.com')).toBeInTheDocument()
    expect(userQueries(calls).at(-1)?.query.get('offset')).toBe('0')
  })

  it('cancelling the delete and MFA reset confirmations sends no request; the page size changes', async () => {
    const users: User[] = [
      ADMIN,
      AYSE,
      ...Array.from(
        { length: 10 },
        (_, index) =>
          ({ ...CAN, id: `k${index}`, email: `kisi${index}@example.com` }) as unknown as User,
      ),
    ]
    const { calls } = settingsApi(users)
    renderWithProviders(<SettingsPage />)
    const ayse = await rowOf(AYSE.email)

    await userEvent.click(within(ayse).getByRole('button', { name: t('settings.deleteUser') }))
    let dialog = await screen.findByRole('dialog', { name: t('settings.deleteUser') })
    await userEvent.click(within(dialog).getByRole('button', { name: t('app.cancel') }))
    expect(screen.queryByRole('dialog')).toBeNull()

    await userEvent.click(within(ayse).getByRole('button', { name: t('settings.mfa.adminReset') }))
    dialog = await screen.findByRole('dialog', { name: t('settings.mfa.adminResetTitle') })
    await userEvent.click(within(dialog).getByRole('button', { name: t('app.cancel') }))
    expect(screen.queryByRole('dialog')).toBeNull()
    expect(calls.some((call) => call.method !== 'GET')).toBe(false)

    // 12 users: when page size 25 is chosen, all are requested on one page.
    const pager = screen.getAllByRole('navigation', { name: t('app.page') }).at(-1)!
    await userEvent.selectOptions(within(pager).getByRole('combobox'), '25')
    await waitFor(() => expect(userQueries(calls).at(-1)?.query.get('limit')).toBe('25'))
    expect(await rowOf('kisi9@example.com')).toBeInTheDocument()
  })

  it('MFA reset: the email is typed, the POST body is sent; rejection and success are reported', async () => {
    let refuse = true
    const { calls } = settingsApi([ADMIN, AYSE], {
      [`POST /v1/users/${AYSE.id}/mfa/reset`]: () =>
        refuse
          ? apiError(403, 'mfa_reset_denied_for_test', 'Bu kullanicinin MFA si korunuyor.')
          : {},
    })
    renderWithProviders(<SettingsPage />)
    await userEvent.click(
      within(await rowOf(AYSE.email)).getByRole('button', { name: t('settings.mfa.adminReset') }),
    )
    const dialog = await screen.findByRole('dialog', { name: t('settings.mfa.adminResetTitle') })
    await userEvent.type(within(dialog).getByRole('textbox'), AYSE.email)
    const confirm = within(dialog).getByRole('button', { name: t('app.confirm') })
    await userEvent.click(confirm)
    await waitFor(() =>
      expect(lastToast()).toMatchObject({
        tone: 'danger',
        title: 'Bu kullanicinin MFA si korunuyor.',
      }),
    )

    refuse = false
    await userEvent.click(confirm)
    await waitFor(() =>
      expect(lastToast()).toMatchObject({ tone: 'ok', title: t('settings.mfa.resetDone') }),
    )
    expect(calls.find((call) => call.path === `/v1/users/${AYSE.id}/mfa/reset`)?.body).toEqual({
      confirm_name: AYSE.email,
    })
    expect(screen.queryByRole('dialog')).toBeNull()
  })

  it('the edit button opens the user dialog; a name change is saved and the list refreshes', async () => {
    const users: User[] = [ADMIN, { ...AYSE }]
    const { calls } = settingsApi(users, {
      [`PATCH /v1/users/${AYSE.id}`]: (call: RecordedCall) => {
        Object.assign(users[1]!, call.body)
        return users[1]
      },
    })
    renderWithProviders(<SettingsPage />)
    await userEvent.click(
      within(await rowOf(AYSE.email)).getByRole('button', { name: t('settings.editUser') }),
    )
    const dialog = await screen.findByRole('dialog', { name: t('settings.editUser') })
    expect(within(dialog).getByText(AYSE.email)).toBeInTheDocument()
    const name = within(dialog).getByLabelText(`${t('settings.displayName')}*`)
    await userEvent.clear(name)
    // Whitespace only is not a valid name.
    await userEvent.type(name, '   ')
    expect(within(dialog).getByRole('button', { name: t('app.save') })).toBeDisabled()
    await userEvent.clear(name)
    await userEvent.type(name, ' Ayse Yilmaz ')
    const before = userQueries(calls).length
    await userEvent.click(within(dialog).getByRole('button', { name: t('app.save') }))

    await waitFor(() =>
      expect(lastToast()).toMatchObject({ tone: 'ok', title: t('settings.userUpdated') }),
    )
    expect(calls.find((call) => call.method === 'PATCH')?.body).toEqual({
      display_name: 'Ayse Yilmaz',
    })
    expect(screen.queryByRole('dialog')).toBeNull()
    expect(await screen.findByText('Ayse Yilmaz')).toBeInTheDocument()
    expect(userQueries(calls).length).toBeGreaterThan(before)
  })

  it('a user with read permission only sees the list, cannot create and cannot act on rows', async () => {
    useAuthStore.setState({
      user: {
        ...ADMIN,
        roles: ['security_auditor'],
        permissions: { global: ['users:read'], all_projects: [], projects: {}, read_only: true },
      },
    })
    settingsApi([ADMIN, AYSE])
    renderWithProviders(<SettingsPage />)
    const ayse = await rowOf(AYSE.email)
    expect(within(ayse).queryByRole('button')).toBeNull()
    expect(screen.queryByRole('button', { name: t('settings.createUser') })).toBeNull()
  })

  describe('appearance', () => {
    afterEach(async () => {
      await i18n.changeLanguage('en')
      localStorage.removeItem('akort.language')
    })

    it('theme, density and language choices apply immediately', async () => {
      settingsApi([ADMIN])
      renderWithProviders(<SettingsPage />)
      await userEvent.click(screen.getByRole('button', { name: t('settings.appearance') }))
      await userEvent.click(await screen.findByRole('option', { name: t('app.theme.light') }))
      expect(useUiStore.getState().theme).toBe('light')

      await userEvent.click(
        within(screen.getByRole('radiogroup', { name: t('settings.density') })).getByRole('radio', {
          name: t('settings.densityOptions.compact'),
        }),
      )
      expect(useUiStore.getState().density).toBe('compact')

      await userEvent.click(screen.getByRole('button', { name: t('settings.language') }))
      await userEvent.click(await screen.findByRole('option', { name: 'Türkçe' }))
      await waitFor(() => expect(i18n.language).toBe('tr'))
      expect(
        await screen.findByRole('heading', { name: i18n.getFixedT('tr')('settings.title') }),
      ).toBeInTheDocument()
      expect(localStorage.getItem('akort.language')).toBe('tr')
    })
  })
})
