import { screen, waitFor, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import QRCode from 'qrcode'
import i18n from '@/i18n'
import { apiError, page, stubApi } from '@/components/domain/lifecycle.testing'
import { useToastStore } from '@/components/ui/feedback'
import { renderWithProviders } from '@/test/utils'
import { tokenStorage } from '@/lib/api'
import { useAuthStore } from '@/store/auth'
import type { MfaStatus, User } from '@/lib/types'
import SettingsPage from '@/pages/SettingsPage'
import { MfaPanel, MfaSecretView } from './Mfa'

vi.mock('qrcode', () => ({
  default: { toDataURL: vi.fn(async () => 'data:image/png;base64,QR') },
}))

const t = (key: string, options?: Record<string, unknown>) => i18n.t(key, options)

const ME: User = {
  id: 'u-me',
  email: 'ben@example.com',
  display_name: 'Ben',
  is_active: true,
  last_login_at: null,
  roles: ['researcher'],
  auth_provider: 'local',
  mfa_enabled: false,
}

const status = (overrides: Partial<MfaStatus> = {}): MfaStatus => ({
  enabled: false,
  enabled_at: null,
  required: false,
  managed_by_idp: false,
  recovery_codes_remaining: 0,
  ...overrides,
})

function signIn(user: User) {
  useAuthStore.setState({ user, isReady: true })
  tokenStorage.set({ access_token: 'eski-erisim', refresh_token: 'eski-yenileme' })
}

describe('Settings: two-factor authentication panel', () => {
  beforeEach(() => signIn(ME))
  afterEach(() => {
    vi.unstubAllGlobals()
    tokenStorage.clear()
  })

  it('enable: password, QR and code, recovery codes; this session continues with the new token', async () => {
    let enabled = false
    const { calls } = stubApi({
      '/v1/auth/mfa': () =>
        enabled
          ? status({
              enabled: true,
              enabled_at: '2026-10-02T08:00:00Z',
              recovery_codes_remaining: 10,
            })
          : status(),
      'POST /v1/auth/mfa/setup': {
        secret: 'JBSWY3DPEHPK3PXPJBSWY3DPEHPK3PXP',
        otpauth_uri: 'otpauth://totp/Akort:ben@example.com?secret=JBSWY3DPEHPK3PXP',
        issuer: 'Akort',
        account: ME.email,
      },
      'POST /v1/auth/mfa/enable': () => {
        enabled = true
        return {
          access_token: 'yeni-erisim',
          refresh_token: 'yeni-yenileme',
          token_type: 'bearer',
          expires_in: 1800,
          user: { ...ME, mfa_enabled: true },
          recovery_codes: ['abcde-fghjk', 'mnpqr-stuvw'],
        }
      },
    })
    renderWithProviders(<MfaPanel />)
    expect(await screen.findByTestId('mfa-state')).toHaveTextContent(t('settings.mfa.off'))
    await userEvent.click(screen.getByRole('button', { name: t('settings.mfa.enable') }))
    const dialog = await screen.findByRole('dialog')
    await userEvent.type(
      within(dialog).getByLabelText(new RegExp(t('auth.password'))),
      'gizli-parola-1',
    )
    await userEvent.click(within(dialog).getByRole('button', { name: t('auth.mfa.next') }))
    expect(await within(dialog).findByTestId('mfa-qr')).toBeInTheDocument()
    await userEvent.type(within(dialog).getByLabelText(new RegExp(t('auth.mfa.code'))), '123456')
    await userEvent.click(within(dialog).getByRole('button', { name: t('auth.mfa.confirm') }))
    expect(await within(dialog).findByTestId('recovery-codes')).toHaveTextContent('mnpqr-stuvw')
    // The other sessions were closed; this tab uses the new token.
    expect(tokenStorage.access).toBe('yeni-erisim')
    await userEvent.click(within(dialog).getByLabelText(t('auth.mfa.saved')))
    await userEvent.click(within(dialog).getByRole('button', { name: t('auth.mfa.continue') }))
    await waitFor(() => expect(screen.queryByRole('dialog')).toBeNull())
    expect(await screen.findByTestId('mfa-state')).toHaveTextContent(t('settings.mfa.on'))
    expect(calls.find((c) => c.path === '/v1/auth/mfa/setup')?.body).toEqual({
      password: 'gizli-parola-1',
    })
    expect(calls.find((c) => c.path === '/v1/auth/mfa/enable')?.body).toEqual({ code: '123456' })
    // The secret and the codes are not written to browser storage.
    expect(JSON.stringify({ ...localStorage, ...sessionStorage })).not.toContain('JBSWY3DP')
    expect(JSON.stringify({ ...localStorage, ...sessionStorage })).not.toContain('abcde-fghjk')
  })

  it('disabling asks for the password and a code; a recovery code works too', async () => {
    const { calls } = stubApi({
      '/v1/auth/mfa': status({ enabled: true, recovery_codes_remaining: 8 }),
      'POST /v1/auth/mfa/disable': status(),
    })
    renderWithProviders(<MfaPanel />)
    await userEvent.click(await screen.findByRole('button', { name: t('settings.mfa.disable') }))
    const dialog = await screen.findByRole('dialog')
    const confirm = within(dialog).getByRole('button', { name: t('settings.mfa.disable') })
    expect(confirm).toBeDisabled()
    await userEvent.type(
      within(dialog).getByLabelText(new RegExp(t('auth.password'))),
      'gizli-parola-1',
    )
    await userEvent.click(within(dialog).getByRole('button', { name: t('auth.mfa.useRecovery') }))
    await userEvent.type(
      within(dialog).getByLabelText(new RegExp(t('auth.mfa.recoveryCode'))),
      'abcde-fghjk',
    )
    await userEvent.click(confirm)
    await waitFor(() =>
      expect(calls.find((c) => c.path === '/v1/auth/mfa/disable')?.body).toEqual({
        password: 'gizli-parola-1',
        code: 'abcde-fghjk',
      }),
    )
  })

  it('new recovery codes are generated with a code and shown once', async () => {
    const { calls } = stubApi({
      '/v1/auth/mfa': status({ enabled: true, recovery_codes_remaining: 2 }),
      'POST /v1/auth/mfa/recovery-codes': { recovery_codes: ['yeni2-kod23', 'yeni3-kod34'] },
    })
    renderWithProviders(<MfaPanel />)
    // Few-codes-left warning.
    expect(await screen.findByText(new RegExp(t('settings.mfa.remainingLow')))).toBeInTheDocument()
    await userEvent.click(screen.getByRole('button', { name: t('settings.mfa.regenerate') }))
    const dialog = await screen.findByRole('dialog')
    await userEvent.type(within(dialog).getByLabelText(new RegExp(t('auth.mfa.code'))), '654321')
    await userEvent.click(
      within(dialog).getByRole('button', { name: t('settings.mfa.regenerate') }),
    )
    expect(await within(dialog).findByTestId('recovery-codes')).toHaveTextContent('yeni2-kod23')
    expect(calls.find((c) => c.path === '/v1/auth/mfa/recovery-codes')?.body).toEqual({
      code: '654321',
    })
  })

  it('no disabling for a required role; no action on an SSO account, with an explanation', async () => {
    stubApi({
      '/v1/auth/mfa': status({ enabled: true, required: true, recovery_codes_remaining: 10 }),
    })
    const first = renderWithProviders(<MfaPanel />)
    expect(await screen.findByText(t('settings.mfa.required'))).toBeInTheDocument()
    expect(screen.queryByRole('button', { name: t('settings.mfa.disable') })).toBeNull()
    first.unmount()
    vi.unstubAllGlobals()

    stubApi({ '/v1/auth/mfa': status({ managed_by_idp: true }) })
    renderWithProviders(<MfaPanel />)
    expect(await screen.findByText(t('settings.mfa.sso'))).toBeInTheDocument()
    expect(screen.queryByRole('button', { name: t('settings.mfa.enable') })).toBeNull()
  })
})

const SETUP = {
  secret: 'JBSWY3DPEHPK3PXPJBSWY3DPEHPK3PXP',
  otpauth_uri: 'otpauth://totp/Akort:ben@example.com?secret=JBSWY3DPEHPK3PXP',
  issuer: 'Akort',
  account: ME.email,
}

const ENABLED = {
  access_token: 'yeni-erisim',
  refresh_token: 'yeni-yenileme',
  token_type: 'bearer',
  expires_in: 1800,
  user: { ...ME, mfa_enabled: true },
  recovery_codes: ['abcde-fghjk', 'mnpqr-stuvw'],
}

/** Runs the enable flow up to the recovery codes. */
async function enableUntilCodes() {
  await userEvent.click(await screen.findByRole('button', { name: t('settings.mfa.enable') }))
  const dialog = await screen.findByRole('dialog')
  await userEvent.type(within(dialog).getByLabelText(new RegExp(t('auth.password'))), 'parola-123')
  await userEvent.click(within(dialog).getByRole('button', { name: t('auth.mfa.next') }))
  await userEvent.type(
    await within(dialog).findByLabelText(new RegExp(t('auth.mfa.code'))),
    '123456',
  )
  await userEvent.click(within(dialog).getByRole('button', { name: t('auth.mfa.confirm') }))
  await within(dialog).findByTestId('recovery-codes')
  return dialog
}

describe('Settings: two-factor authentication error and copy paths', () => {
  beforeEach(() => {
    signIn(ME)
    useToastStore.setState({ toasts: [] })
  })
  afterEach(() => {
    vi.unstubAllGlobals()
    tokenStorage.clear()
    Object.defineProperty(navigator, 'clipboard', { value: undefined, configurable: true })
  })

  it('if the setup password is rejected the reason shows in the dialog; after cancelling and reopening the fields are empty', async () => {
    stubApi({
      '/v1/auth/mfa': status(),
      'POST /v1/auth/mfa/setup': apiError(400, 'invalid_password_for_test', 'Parola yanlis.'),
    })
    renderWithProviders(<MfaPanel />)
    await userEvent.click(await screen.findByRole('button', { name: t('settings.mfa.enable') }))
    const dialog = await screen.findByRole('dialog')
    const password = within(dialog).getByLabelText(new RegExp(t('auth.password')))
    await userEvent.type(password, 'yanlis-parola')
    await userEvent.click(within(dialog).getByRole('button', { name: t('auth.mfa.next') }))
    expect(await within(dialog).findByText('Parola yanlis.')).toBeInTheDocument()
    expect(password).toHaveValue('yanlis-parola')

    await userEvent.keyboard('{Escape}')
    expect(screen.queryByRole('dialog')).toBeNull()
    await userEvent.click(screen.getByRole('button', { name: t('settings.mfa.enable') }))
    const again = await screen.findByRole('dialog')
    expect(within(again).queryByText('Parola yanlis.')).toBeNull()
    expect(within(again).getByLabelText(new RegExp(t('auth.password')))).toHaveValue('')
  })

  it('the dialog does not close while recovery codes are shown; cannot continue without the "I saved them" confirmation', async () => {
    stubApi({
      '/v1/auth/mfa': status(),
      'POST /v1/auth/mfa/setup': SETUP,
      'POST /v1/auth/mfa/enable': ENABLED,
    })
    renderWithProviders(<MfaPanel />)
    const dialog = await enableUntilCodes()
    await userEvent.keyboard('{Escape}')
    await userEvent.click(within(dialog).getByRole('button', { name: t('app.close') }))
    expect(screen.getByRole('dialog')).toBeInTheDocument()
    const done = within(dialog).getByRole('button', { name: t('auth.mfa.continue') })
    expect(done).toBeDisabled()
    await userEvent.click(within(dialog).getByRole('switch', { name: t('auth.mfa.saved') }))
    await userEvent.click(done)
    expect(screen.queryByRole('dialog')).toBeNull()
    expect(useToastStore.getState().toasts.at(-1)).toMatchObject({
      tone: 'ok',
      title: t('settings.mfa.enabledToast'),
    })
  })

  it('the key and recovery codes are copied; a warning appears if copying fails', async () => {
    const writeText = vi.fn(async () => undefined)
    Object.defineProperty(navigator, 'clipboard', { value: { writeText }, configurable: true })
    const { calls } = stubApi({
      '/v1/auth/mfa': status(),
      'POST /v1/auth/mfa/setup': SETUP,
      'POST /v1/auth/mfa/enable': ENABLED,
    })
    renderWithProviders(<MfaPanel />)
    await userEvent.click(await screen.findByRole('button', { name: t('settings.mfa.enable') }))
    const dialog = await screen.findByRole('dialog')
    await userEvent.type(
      within(dialog).getByLabelText(new RegExp(t('auth.password'))),
      'parola-123',
    )
    await userEvent.click(within(dialog).getByRole('button', { name: t('auth.mfa.next') }))
    // The key is shown in groups of four and copied without spaces.
    expect(await within(dialog).findByTestId('mfa-secret')).toHaveTextContent('JBSW Y3DP')
    await userEvent.click(within(dialog).getByRole('button', { name: t('auth.mfa.copySecret') }))
    expect(writeText).toHaveBeenLastCalledWith(SETUP.secret)
    // The copy button does not submit the code form (it used to request enabling with no code).
    expect(calls.some((call) => call.path === '/v1/auth/mfa/enable')).toBe(false)
    expect(within(dialog).getByTestId('mfa-secret')).toBeInTheDocument()
    expect(useToastStore.getState().toasts.at(-1)).toMatchObject({
      tone: 'ok',
      title: t('auth.mfa.copied'),
    })

    // No clipboard over HTTP: it does not say "copied".
    Object.defineProperty(navigator, 'clipboard', { value: undefined, configurable: true })
    Object.defineProperty(document, 'execCommand', { value: () => false, configurable: true })
    await userEvent.click(within(dialog).getByRole('button', { name: t('auth.mfa.copySecret') }))
    await waitFor(() =>
      expect(useToastStore.getState().toasts.at(-1)).toMatchObject({
        tone: 'warn',
        title: t('app.copyFailed'),
      }),
    )

    Object.defineProperty(navigator, 'clipboard', { value: { writeText }, configurable: true })
    await userEvent.type(within(dialog).getByLabelText(new RegExp(t('auth.mfa.code'))), '123456')
    await userEvent.click(within(dialog).getByRole('button', { name: t('auth.mfa.confirm') }))
    await within(dialog).findByTestId('recovery-codes')
    await userEvent.click(within(dialog).getByRole('button', { name: t('auth.mfa.copyCodes') }))
    expect(writeText).toHaveBeenLastCalledWith('abcde-fghjk\nmnpqr-stuvw')
  })

  it('recovery codes are downloaded as a text file with a title', async () => {
    const original = { create: URL.createObjectURL, revoke: URL.revokeObjectURL }
    const blobs: Blob[] = []
    const downloads: string[] = []
    URL.createObjectURL = vi.fn((blob: Blob | MediaSource) => {
      blobs.push(blob as Blob)
      return 'blob:kodlar'
    })
    URL.revokeObjectURL = vi.fn()
    const click = vi.spyOn(HTMLAnchorElement.prototype, 'click').mockImplementation(function (
      this: HTMLAnchorElement,
    ) {
      downloads.push(this.download)
    })
    try {
      stubApi({
        '/v1/auth/mfa': status(),
        'POST /v1/auth/mfa/setup': SETUP,
        'POST /v1/auth/mfa/enable': ENABLED,
      })
      renderWithProviders(<MfaPanel />)
      const dialog = await enableUntilCodes()
      await userEvent.click(
        within(dialog).getByRole('button', { name: t('auth.mfa.downloadCodes') }),
      )
      expect(downloads).toEqual(['akort-recovery-codes.txt'])
      const text = await new Promise<string>((resolve) => {
        const reader = new FileReader()
        reader.onload = () => resolve(String(reader.result))
        reader.readAsText(blobs[0]!)
      })
      expect(text).toContain(t('auth.mfa.codesFileHeader', { account: ME.email }))
      expect(text).toContain('abcde-fghjk\nmnpqr-stuvw')
      expect(URL.revokeObjectURL).toHaveBeenCalledWith('blob:kodlar')
    } finally {
      click.mockRestore()
      URL.createObjectURL = original.create
      URL.revokeObjectURL = original.revoke
    }
  })

  it('a disable rejection is shown in the dialog; switching back to the app code clears the code field', async () => {
    stubApi({
      '/v1/auth/mfa': status({ enabled: true, recovery_codes_remaining: 8 }),
      'POST /v1/auth/mfa/disable': apiError(400, 'mfa_invalid_for_test', 'Kod gecersiz.'),
    })
    renderWithProviders(<MfaPanel />)
    await userEvent.click(await screen.findByRole('button', { name: t('settings.mfa.disable') }))
    const dialog = await screen.findByRole('dialog')
    await userEvent.type(
      within(dialog).getByLabelText(new RegExp(t('auth.password'))),
      'gizli-parola-1',
    )
    await userEvent.type(within(dialog).getByLabelText(new RegExp(t('auth.mfa.code'))), '000000')
    await userEvent.click(within(dialog).getByRole('button', { name: t('settings.mfa.disable') }))
    expect(await within(dialog).findByText('Kod gecersiz.')).toBeInTheDocument()

    await userEvent.click(within(dialog).getByRole('button', { name: t('auth.mfa.useRecovery') }))
    expect(within(dialog).getByLabelText(new RegExp(t('auth.mfa.recoveryCode')))).toHaveValue('')
    await userEvent.click(within(dialog).getByRole('button', { name: t('auth.mfa.useApp') }))
    expect(within(dialog).getByLabelText(new RegExp(t('auth.mfa.code')))).toHaveValue('')
    await userEvent.click(within(dialog).getByRole('button', { name: t('app.cancel') }))
    expect(screen.queryByRole('dialog')).toBeNull()
  })

  it('the dialog does not close while new codes are shown; the status is requested again when done', async () => {
    const { calls } = stubApi({
      '/v1/auth/mfa': status({ enabled: true, recovery_codes_remaining: 2 }),
      'POST /v1/auth/mfa/recovery-codes': { recovery_codes: ['yeni2-kod23', 'yeni3-kod34'] },
    })
    renderWithProviders(<MfaPanel />)
    await userEvent.click(await screen.findByRole('button', { name: t('settings.mfa.regenerate') }))
    const dialog = await screen.findByRole('dialog')
    await userEvent.type(within(dialog).getByLabelText(new RegExp(t('auth.mfa.code'))), '654321')
    await userEvent.click(
      within(dialog).getByRole('button', { name: t('settings.mfa.regenerate') }),
    )
    await within(dialog).findByTestId('recovery-codes')
    await userEvent.keyboard('{Escape}')
    expect(screen.getByRole('dialog')).toBeInTheDocument()

    const before = calls.filter((call) => call.path === '/v1/auth/mfa').length
    await userEvent.click(within(dialog).getByRole('switch', { name: t('auth.mfa.saved') }))
    await userEvent.click(within(dialog).getByRole('button', { name: t('auth.mfa.continue') }))
    expect(screen.queryByRole('dialog')).toBeNull()
    await waitFor(() =>
      expect(calls.filter((call) => call.path === '/v1/auth/mfa').length).toBeGreaterThan(before),
    )
  })

  it('if the QR cannot be generated a placeholder appears and the key to enter by hand is still shown', async () => {
    vi.mocked(QRCode.toDataURL).mockRejectedValueOnce(new Error('no qr') as never)
    renderWithProviders(<MfaSecretView setup={SETUP} />)
    expect(await screen.findByTestId('mfa-secret')).toBeInTheDocument()
    await new Promise((resolve) => setTimeout(resolve, 0))
    expect(screen.queryByTestId('mfa-qr')).toBeNull()
  })
})

describe('Settings: admin MFA reset', () => {
  const ADMIN: User = {
    ...ME,
    id: 'u-admin',
    email: 'admin@example.com',
    roles: ['admin'],
    mfa_enabled: true,
  }
  const LOST: User = { ...ME, id: 'u-lost', email: 'kayip@example.com', mfa_enabled: true }
  const PLAIN: User = { ...ME, id: 'u-plain', email: 'duz@example.com', mfa_enabled: false }
  const SSO: User = {
    ...ME,
    id: 'u-sso',
    email: 'sso@example.com',
    auth_provider: 'oidc',
    mfa_enabled: false,
  }

  beforeEach(() => signIn(ADMIN))
  afterEach(() => {
    vi.unstubAllGlobals()
    tokenStorage.clear()
  })

  it('MFA status is in the list; reset only for another user who has it on, with email confirmation', async () => {
    const { calls } = stubApi({
      '/v1/auth/mfa': status({ enabled: true, recovery_codes_remaining: 10 }),
      '/v1/users': page([ADMIN, LOST, PLAIN, SSO]),
      [`POST /v1/users/${LOST.id}/mfa/reset`]: { ...LOST, mfa_enabled: false },
      '/v1/credentials': [],
      '/v1/api-tokens': [],
      '/v1/webhooks': [],
    })
    renderWithProviders(<SettingsPage />)
    const resets = await screen.findAllByRole('button', { name: t('settings.mfa.adminReset') })
    // No button for themselves (the admin) or for users with MFA off / SSO users.
    expect(resets).toHaveLength(1)
    expect(screen.getAllByText(t('settings.mfa.ssoBadge')).length).toBeGreaterThan(0)

    await userEvent.click(resets[0])
    const dialog = await screen.findByRole('dialog')
    const confirm = within(dialog).getByRole('button', { name: t('app.confirm') })
    expect(confirm).toBeDisabled()
    await userEvent.type(within(dialog).getAllByRole('textbox')[0], LOST.email)
    await userEvent.click(confirm)
    await waitFor(() =>
      expect(calls.find((c) => c.path === `/v1/users/${LOST.id}/mfa/reset`)?.body).toEqual({
        confirm_name: LOST.email,
      }),
    )
  })
})
