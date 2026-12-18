import { screen, waitFor } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { Route, Routes } from 'react-router-dom'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import i18n from '@/i18n'
import { stubApi } from '@/components/domain/lifecycle.testing'
import { renderWithProviders } from '@/test/utils'
import { tokenStorage } from '@/lib/api'
import { useAuthStore } from '@/store/auth'
import type { TokenResponse } from '@/lib/types'
import LoginPage from './LoginPage'

// jsdom has no canvas: the QR image is produced with fake data.
vi.mock('qrcode', () => ({
  default: { toDataURL: vi.fn(async () => 'data:image/png;base64,QR') },
}))

const t = (key: string, options?: Record<string, unknown>) => i18n.t(key, options)
const MFA_TOKEN = 'mfa.ara.belirtec.0123456789abcdef'
const EMAIL = 'ali@example.com'

const tokens = (): TokenResponse => ({
  access_token: 'erisim-belirteci',
  refresh_token: 'yenileme-belirteci',
  token_type: 'bearer',
  expires_in: 1800,
  user: {
    id: 'u-ali',
    email: EMAIL,
    display_name: 'Ali',
    is_active: true,
    last_login_at: null,
    roles: ['researcher'],
    mfa_enabled: true,
  },
})

const challenge = (purpose: 'verify' | 'setup') => ({
  mfa_required: true,
  purpose,
  mfa_token: MFA_TOKEN,
  expires_in: 300,
})

function mount() {
  return renderWithProviders(
    <Routes>
      <Route path="/login" element={<LoginPage />} />
      <Route path="/app" element={<p>uygulama</p>} />
    </Routes>,
    { route: '/login' },
  )
}

async function signIn() {
  await userEvent.type(screen.getByLabelText(new RegExp(t('auth.email'))), EMAIL)
  await userEvent.type(screen.getByLabelText(new RegExp(t('auth.password'))), 'gizli-parola-1')
  await userEvent.click(screen.getByRole('button', { name: t('auth.submit') }))
}

describe('Two-step sign-in', () => {
  beforeEach(() => {
    tokenStorage.clear()
    useAuthStore.setState({ user: null, isReady: true })
  })
  afterEach(() => vi.unstubAllGlobals())

  it('even with a correct password the session opens only after the second step', async () => {
    const { calls } = stubApi({
      '/v1/auth/oidc/config': { enabled: false, provider_name: '' },
      'POST /v1/auth/login': challenge('verify'),
      'POST /v1/auth/mfa/verify': () => tokens(),
    })
    mount()
    await signIn()
    const code = await screen.findByLabelText(new RegExp(t('auth.mfa.code')))
    // No session yet: the token was not stored.
    expect(tokenStorage.access).toBeNull()
    expect(screen.queryByLabelText(new RegExp(t('auth.password')))).toBeNull()

    await userEvent.type(code, '123 456')
    await userEvent.click(screen.getByRole('button', { name: t('auth.mfa.verify') }))
    expect(await screen.findByText('uygulama')).toBeInTheDocument()
    expect(tokenStorage.access).toBe('erisim-belirteci')
    expect(calls.find((c) => c.path === '/v1/auth/mfa/verify')?.body).toEqual({
      mfa_token: MFA_TOKEN,
      code: '123 456',
    })
  })

  it('can also sign in with a recovery code', async () => {
    const { calls } = stubApi({
      '/v1/auth/oidc/config': { enabled: false, provider_name: '' },
      'POST /v1/auth/login': challenge('verify'),
      'POST /v1/auth/mfa/verify': () => tokens(),
    })
    mount()
    await signIn()
    await userEvent.click(await screen.findByRole('button', { name: t('auth.mfa.useRecovery') }))
    const field = screen.getByLabelText(new RegExp(t('auth.mfa.recoveryCode')))
    const verify = screen.getByRole('button', { name: t('auth.mfa.verify') })
    await userEvent.type(field, 'abcde-fgh')
    expect(verify).toBeDisabled()
    await userEvent.type(field, 'jk')
    await userEvent.click(verify)
    expect(await screen.findByText('uygulama')).toBeInTheDocument()
    expect(calls.find((c) => c.path === '/v1/auth/mfa/verify')?.body).toMatchObject({
      code: 'abcde-fghjk',
    })
  })

  it('a wrong code stays on screen; an expired step goes back to the password', async () => {
    let attempt = 0
    stubApi({
      '/v1/auth/oidc/config': { enabled: false, provider_name: '' },
      'POST /v1/auth/login': challenge('verify'),
      'POST /v1/auth/mfa/verify': () => {
        attempt += 1
        return attempt === 1
          ? new Response(
              JSON.stringify({ code: 'mfa_code_invalid', message: 'Kod hatali', detail: {} }),
              { status: 422 },
            )
          : new Response(
              JSON.stringify({
                code: 'token_expired',
                message: 'Oturum suresi doldu.',
                detail: {},
              }),
              { status: 401 },
            )
      },
    })
    mount()
    await signIn()
    const code = await screen.findByLabelText(new RegExp(t('auth.mfa.code')))
    await userEvent.type(code, '000000')
    await userEvent.click(screen.getByRole('button', { name: t('auth.mfa.verify') }))
    expect(await screen.findByText(t('errors.mfa_code_invalid'))).toBeInTheDocument()

    await userEvent.clear(code)
    await userEvent.type(code, '111111')
    await userEvent.click(screen.getByRole('button', { name: t('auth.mfa.verify') }))
    expect(await screen.findByText(t('auth.mfa.expired'))).toBeInTheDocument()
    expect(screen.getByLabelText(new RegExp(t('auth.password')))).toBeInTheDocument()
    expect(tokenStorage.access).toBeNull()
  })

  it('required setup: QR and key, code; the session does not open before the codes are saved', async () => {
    const { calls } = stubApi({
      '/v1/auth/oidc/config': { enabled: false, provider_name: '' },
      'POST /v1/auth/login': challenge('setup'),
      'POST /v1/auth/mfa/enroll/start': () => ({
        secret: 'JBSWY3DPEHPK3PXPJBSWY3DPEHPK3PXP',
        otpauth_uri: 'otpauth://totp/Akort:ali@example.com?secret=JBSWY3DPEHPK3PXP',
        issuer: 'Akort',
        account: EMAIL,
      }),
      'POST /v1/auth/mfa/enroll/finish': () => ({
        ...tokens(),
        recovery_codes: ['abcde-fghjk', 'mnpqr-stuvw'],
      }),
    })
    mount()
    await signIn()
    expect(await screen.findByText(t('auth.mfa.setupTitle'))).toBeInTheDocument()
    expect(await screen.findByTestId('mfa-secret')).toHaveTextContent('JBSW Y3DP EHPK')
    expect(await screen.findByTestId('mfa-qr')).toHaveAttribute('src', 'data:image/png;base64,QR')

    await userEvent.type(screen.getByLabelText(new RegExp(t('auth.mfa.code'))), '654321')
    await userEvent.click(screen.getByRole('button', { name: t('auth.mfa.confirm') }))
    expect(await screen.findByTestId('recovery-codes')).toHaveTextContent('abcde-fghjk')
    // No session is opened until saving the codes is confirmed.
    expect(tokenStorage.access).toBeNull()
    const proceed = screen.getByRole('button', { name: t('auth.mfa.continue') })
    expect(proceed).toBeDisabled()
    await userEvent.click(screen.getByLabelText(t('auth.mfa.saved')))
    await userEvent.click(proceed)
    expect(await screen.findByText('uygulama')).toBeInTheDocument()
    expect(tokenStorage.access).toBe('erisim-belirteci')
    expect(calls.find((c) => c.path === '/v1/auth/mfa/enroll/start')?.body).toEqual({
      mfa_token: MFA_TOKEN,
    })
  })

  it('sign-in is a single step while MFA is off', async () => {
    stubApi({
      '/v1/auth/oidc/config': { enabled: false, provider_name: '' },
      'POST /v1/auth/login': () => tokens(),
    })
    mount()
    await signIn()
    expect(await screen.findByText('uygulama')).toBeInTheDocument()
    await waitFor(() => expect(useAuthStore.getState().user?.email).toBe(EMAIL))
  })
})
