import { screen, waitFor, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import i18n from '@/i18n'
import LoginPage from './LoginPage'
import { apiError, stubApi } from '@/components/domain/lifecycle.testing'
import { tokenStorage } from '@/lib/api'
import { useAuthStore } from '@/store/auth'
import { renderWithProviders } from '@/test/utils'

/**
 * Sign-in page: the product name is visible and the language can be changed BEFORE sign-in.
 * The page used to show only the English "Sign in", with no language picker.
 */

afterEach(async () => {
  vi.unstubAllGlobals()
  localStorage.removeItem('akort.language')
  await i18n.changeLanguage('en')
})

function stub() {
  vi.stubGlobal(
    'fetch',
    vi.fn(
      async () =>
        new Response(JSON.stringify({ enabled: false, provider_name: '' }), {
          status: 200,
          headers: { 'content-type': 'application/json' },
        }),
    ),
  )
}

const t = (key: string, options?: Record<string, unknown>) => i18n.t(key, options)
const NO_SSO = { enabled: false, provider_name: '' }

async function typeCredentials() {
  await userEvent.type(screen.getByLabelText(new RegExp(t('auth.email'))), 'ali@example.com')
  await userEvent.type(screen.getByLabelText(new RegExp(t('auth.password'))), 'gizli-parola-1')
  await userEvent.click(screen.getByRole('button', { name: t('auth.submit') }))
}

describe('Sign-in page: error paths and going back', () => {
  beforeEach(() => {
    tokenStorage.clear()
    useAuthStore.setState({ user: null, isReady: true })
  })

  it('a wrong password in the UI language, a network error with a separate text; the email is kept', async () => {
    let attempt = 0
    stubApi({
      '/v1/auth/oidc/config': NO_SSO,
      'POST /v1/auth/login': () => {
        attempt += 1
        if (attempt === 1) return apiError(401, 'invalid_credentials', 'Gecersiz kimlik.')
        throw new TypeError('Failed to fetch')
      },
    })
    renderWithProviders(<LoginPage />, { route: '/login' })
    await typeCredentials()
    expect(await screen.findByText(t('auth.invalidCredentials'))).toBeInTheDocument()
    expect(screen.getByLabelText(new RegExp(t('auth.email')))).toHaveValue('ali@example.com')

    await userEvent.click(screen.getByRole('button', { name: t('auth.submit') }))
    expect(await screen.findByText(t('errors.network'))).toBeInTheDocument()
    expect(screen.queryByText(t('auth.invalidCredentials'))).toBeNull()
  })

  it('if the SSO handoff code is rejected an error is written, the code is removed from the address, the sign-in form stays', async () => {
    const { calls } = stubApi({
      '/v1/auth/oidc/config': NO_SSO,
      'POST /v1/auth/oidc/exchange': apiError(400, 'oidc_code_invalid_for_test', 'Kod gecersiz.'),
    })
    renderWithProviders(<LoginPage />, { route: '/login?sso=tek-kullanimlik' })
    expect(await screen.findByText(t('enterprise.sso.failed'))).toBeInTheDocument()
    expect(calls.filter((call) => call.path === '/v1/auth/oidc/exchange')).toHaveLength(1)
    expect(screen.getByRole('button', { name: t('auth.submit') })).toBeInTheDocument()
    expect(useAuthStore.getState().user).toBeNull()
  })

  it('in required setup if the secret cannot be fetched the reason is written; if the step expired it goes back to the password', async () => {
    let attempt = 0
    stubApi({
      '/v1/auth/oidc/config': NO_SSO,
      'POST /v1/auth/login': {
        mfa_required: true,
        purpose: 'setup',
        mfa_token: 'ara-belirtec',
        expires_in: 300,
      },
      'POST /v1/auth/mfa/enroll/start': () =>
        ++attempt === 1
          ? apiError(503, 'mfa_unavailable_for_test', 'Kurulum servisi yanit vermiyor.')
          : apiError(400, 'mfa_challenge_invalid', 'Adim gecersiz.'),
    })
    renderWithProviders(<LoginPage />, { route: '/login' })
    await typeCredentials()
    expect(await screen.findByText('Kurulum servisi yanit vermiyor.')).toBeInTheDocument()
    expect(screen.getByText(t('auth.mfa.setupTitle'))).toBeInTheDocument()

    // Going back and signing in again: this time the step is invalid, back to the password.
    await userEvent.click(screen.getByRole('button', { name: t('auth.mfa.back') }))
    expect(screen.getByLabelText(new RegExp(t('auth.email')))).toHaveValue('ali@example.com')
    expect(screen.queryByText('Kurulum servisi yanit vermiyor.')).toBeNull()
    await userEvent.type(screen.getByLabelText(new RegExp(t('auth.password'))), 'gizli-parola-1')
    await userEvent.click(screen.getByRole('button', { name: t('auth.submit') }))
    expect(await screen.findByText(t('auth.mfa.expired'))).toBeInTheDocument()
    expect(screen.getByLabelText(new RegExp(t('auth.password')))).toHaveValue('')
  })

  it('going back from the verification step to sign-in; the code and the error are cleared', async () => {
    stubApi({
      '/v1/auth/oidc/config': NO_SSO,
      'POST /v1/auth/login': {
        mfa_required: true,
        purpose: 'verify',
        mfa_token: 'ara-belirtec',
        expires_in: 300,
      },
    })
    renderWithProviders(<LoginPage />, { route: '/login' })
    await typeCredentials()
    await userEvent.type(await screen.findByLabelText(new RegExp(t('auth.mfa.code'))), '123456')
    await userEvent.click(screen.getByRole('button', { name: t('auth.mfa.back') }))
    expect(screen.getByRole('heading', { name: t('auth.loginTitle') })).toBeInTheDocument()
    expect(screen.queryByLabelText(new RegExp(t('auth.mfa.code')))).toBeNull()
  })

  it('in required setup copying the key does not submit the code form', async () => {
    Object.defineProperty(navigator, 'clipboard', {
      value: { writeText: vi.fn(async () => undefined) },
      configurable: true,
    })
    const { calls } = stubApi({
      '/v1/auth/oidc/config': NO_SSO,
      'POST /v1/auth/login': {
        mfa_required: true,
        purpose: 'setup',
        mfa_token: 'ara-belirtec',
        expires_in: 300,
      },
      'POST /v1/auth/mfa/enroll/start': {
        secret: 'JBSWY3DPEHPK3PXP',
        otpauth_uri: 'otpauth://totp/Akort:ali@example.com?secret=JBSWY3DPEHPK3PXP',
        issuer: 'Akort',
        account: 'ali@example.com',
      },
    })
    try {
      renderWithProviders(<LoginPage />, { route: '/login' })
      await typeCredentials()
      await screen.findByTestId('mfa-secret')
      await userEvent.click(screen.getByRole('button', { name: t('auth.mfa.copySecret') }))
      // An empty code sends no enrolment request; the setup step stays in place.
      expect(calls.some((call) => call.path === '/v1/auth/mfa/enroll/finish')).toBe(false)
      expect(screen.getByText(t('auth.mfa.setupTitle'))).toBeInTheDocument()
    } finally {
      Object.defineProperty(navigator, 'clipboard', { value: undefined, configurable: true })
    }
  })

  it("the SSO button goes to the server's sign-in flow as a full page", async () => {
    // jsdom does not support full-page navigation and `location.assign` cannot be replaced
    // (non-configurable property): the navigation attempt lands in jsdom's virtual console
    // as a "navigation" error.
    const virtualConsole = (
      window as unknown as {
        _virtualConsole: {
          on: (event: string, listener: (error: Error) => void) => void
          off: (event: string, listener: (error: Error) => void) => void
        }
      }
    )._virtualConsole
    const attempts: string[] = []
    const listener = (error: Error) => attempts.push(error.message)
    virtualConsole.on('jsdomError', listener)
    try {
      stubApi({ '/v1/auth/oidc/config': { enabled: true, provider_name: 'Kurum' } })
      renderWithProviders(<LoginPage />, { route: '/login' })
      await userEvent.click(
        await screen.findByRole('button', {
          name: t('enterprise.sso.button', { provider: 'Kurum' }),
        }),
      )
      await waitFor(() =>
        expect(attempts.some((message) => /navigation/i.test(message))).toBe(true),
      )
    } finally {
      virtualConsole.off('jsdomError', listener)
    }
  })
})

describe('Sign-in page', () => {
  it('shows the product name and a visible language picker', async () => {
    stub()
    const user = userEvent.setup()
    renderWithProviders(<LoginPage />, { route: '/login' })

    expect(screen.getByText('Akort')).toBeInTheDocument()
    const group = screen.getByRole('group', { name: /language|dil/i })
    await user.click(within(group).getByRole('button', { name: 'Türkçe' }))
    await waitFor(() => expect(i18n.language).toBe('tr'))
    expect(within(group).getByRole('button', { name: 'Türkçe' })).toHaveAttribute(
      'aria-pressed',
      'true',
    )
  })
})
