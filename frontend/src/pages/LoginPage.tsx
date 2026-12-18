import { KeyRound } from 'lucide-react'
import { useEffect, useRef, useState, type FormEvent } from 'react'
import { useTranslation } from 'react-i18next'
import { Navigate, useNavigate, useSearchParams } from 'react-router-dom'
import { MfaCodeField, MfaSecretView, RecoveryCodes } from '@/components/domain/Mfa'
import { LanguageSwitcher } from '@/components/layout/LanguageSwitcher'
import { Alert, Button, Field, Input, Panel, PanelBody } from '@/components/ui'
import { useOidcConfig } from '@/hooks/enterprise'
import { ApiError, api } from '@/lib/api'
import { codeReady, errorText } from '@/lib/mfa'
import type { MfaChallenge, MfaEnabledResponse, MfaSetup, TokenResponse } from '@/lib/types'
import { useAuthStore } from '@/store/auth'

type Step = 'password' | 'verify' | 'setup' | 'codes'

/** The second step expired or is invalid: back to the password step. */
const CHALLENGE_GONE = new Set([
  'token_expired',
  'invalid_token',
  'invalid_token_type',
  'mfa_challenge_invalid',
  'session_revoked',
  'user_inactive',
])

const API_BASE = (import.meta.env.VITE_API_BASE_URL as string | undefined) ?? '/api'

export default function LoginPage() {
  const { t } = useTranslation()
  const navigate = useNavigate()
  const login = useAuthStore((state) => state.login)
  const completeLogin = useAuthStore((state) => state.completeLogin)
  const user = useAuthStore((state) => state.user)
  const [step, setStep] = useState<Step>('password')
  const [challenge, setChallenge] = useState<MfaChallenge | null>(null)
  const [setup, setSetup] = useState<MfaSetup | null>(null)
  const [code, setCode] = useState('')
  const [recovery, setRecovery] = useState(false)
  // In mandatory setup, the session tokens are held back until saving the recovery
  // codes is confirmed (once the session opens, the page moves on to the app).
  const [pending, setPending] = useState<MfaEnabledResponse | null>(null)
  const [email, setEmail] = useState('')
  const [password, setPassword] = useState('')
  const [error, setError] = useState<string | null>(null)
  const [loading, setLoading] = useState(false)
  const [params, setParams] = useSearchParams()
  const loginWithSso = useAuthStore((state) => state.loginWithSso)
  const { data: sso } = useOidcConfig()
  const exchanged = useRef(false)

  // SSO return: the URL holds NOT a token but a single-use 60 s handoff code.
  // The code is removed from the URL right away so it does not stay in browser history.
  useEffect(() => {
    const code = params.get('sso')
    const failure = params.get('sso_error')
    if (!code && !failure) return
    setParams({}, { replace: true })
    if (failure) {
      setError(t(`enterprise.sso.errors.${failure}`, { defaultValue: t('enterprise.sso.failed') }))
      return
    }
    if (!code || exchanged.current) return
    // StrictMode runs the effect twice; the code is single-use.
    exchanged.current = true
    setLoading(true)
    loginWithSso(code)
      .then(() => navigate('/app'))
      .catch(() => setError(t('enterprise.sso.failed')))
      .finally(() => setLoading(false))
  }, [loginWithSso, navigate, params, setParams, t])

  // Mandatory setup: the secret is generated with the intermediate token (no session).
  useEffect(() => {
    if (step !== 'setup' || !challenge || setup) return
    let active = true
    api
      .post<MfaSetup>('/v1/auth/mfa/enroll/start', { mfa_token: challenge.mfa_token })
      .then((result) => active && setSetup(result))
      .catch((exception) => active && failSecondStep(exception))
    return () => {
      active = false
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [step, challenge, setup])

  if (user) return <Navigate to="/app" replace />

  function backToPassword(message: string | null) {
    setStep('password')
    setChallenge(null)
    setSetup(null)
    setCode('')
    setRecovery(false)
    setError(message)
  }

  function failSecondStep(exception: unknown) {
    if (exception instanceof ApiError && CHALLENGE_GONE.has(exception.code)) {
      backToPassword(t('auth.mfa.expired'))
      return
    }
    setError(errorText(exception, t('errors.network')))
  }

  async function handleSecondStep(event: FormEvent) {
    event.preventDefault()
    if (!challenge) return
    setError(null)
    setLoading(true)
    try {
      if (step === 'verify') {
        const tokens = await api.post<TokenResponse>('/v1/auth/mfa/verify', {
          mfa_token: challenge.mfa_token,
          code,
        })
        completeLogin(tokens)
        navigate('/app')
      } else {
        const enrolled = await api.post<MfaEnabledResponse>('/v1/auth/mfa/enroll/finish', {
          mfa_token: challenge.mfa_token,
          code,
        })
        setPending(enrolled)
        setStep('codes')
      }
    } catch (exception) {
      failSecondStep(exception)
    } finally {
      setLoading(false)
    }
  }

  async function handleSubmit(event: FormEvent) {
    event.preventDefault()
    setError(null)
    setLoading(true)
    try {
      const result = await login(email, password)
      if (result) {
        // The password is correct; the session opens after the second step.
        setPassword('')
        setChallenge(result)
        setStep(result.purpose === 'setup' ? 'setup' : 'verify')
        return
      }
      navigate('/app')
    } catch (exception) {
      if (exception instanceof ApiError) {
        setError(
          exception.code === 'invalid_credentials'
            ? t('auth.invalidCredentials')
            : exception.message,
        )
      } else {
        setError(t('errors.network'))
      }
    } finally {
      setLoading(false)
    }
  }

  return (
    <div className="grid min-h-full place-items-center bg-canvas px-4">
      <div className="pointer-events-none absolute inset-0 bg-grid bg-grid opacity-25" />
      <Panel className="relative w-full max-w-sm">
        <PanelBody className="space-y-5 p-6">
          <div className="flex items-center gap-2.5">
            <div className="grid h-9 w-9 place-items-center rounded-panel bg-signal/12 ring-1 ring-signal/30">
              <svg viewBox="0 0 32 32" className="h-5 w-5" aria-hidden>
                <path
                  d="M6 22.5 L11.5 11 L16 19 L20 13.5 L26 22.5"
                  fill="none"
                  stroke="hsl(var(--signal))"
                  strokeWidth="2.6"
                  strokeLinecap="round"
                  strokeLinejoin="round"
                />
              </svg>
            </div>
            {/* The product name is visible on sign-in too: it used to show only "Sign in". */}
            <div>
              <p className="text-sm font-semibold tracking-tight text-ink">{t('app.name')}</p>
              <p className="text-2xs text-ink-faint">{t('app.tagline')}</p>
            </div>
          </div>

          <div>
            <h1 className="text-base font-semibold text-ink">
              {step === 'password'
                ? t('auth.loginTitle')
                : step === 'verify'
                  ? t('auth.mfa.verifyTitle')
                  : step === 'setup'
                    ? t('auth.mfa.setupTitle')
                    : t('auth.mfa.codesTitle')}
            </h1>
            <p className="mt-0.5 text-xs text-ink-muted">
              {step === 'password'
                ? t('auth.loginSubtitle')
                : step === 'verify'
                  ? recovery
                    ? t('auth.mfa.verifyRecoverySubtitle')
                    : t('auth.mfa.verifySubtitle')
                  : step === 'setup'
                    ? t('auth.mfa.setupSubtitle')
                    : email}
            </p>
          </div>

          {error && <Alert tone="danger">{error}</Alert>}

          {(step === 'verify' || step === 'setup') && (
            <form onSubmit={handleSecondStep} className="space-y-4">
              {step === 'setup' && setup && <MfaSecretView setup={setup} />}
              {(step === 'verify' || setup) && (
                <MfaCodeField
                  value={code}
                  onChange={setCode}
                  recovery={step === 'verify' && recovery}
                  autoFocus
                />
              )}
              <Button
                type="submit"
                variant="primary"
                className="w-full"
                loading={loading}
                disabled={!codeReady(code, step === 'verify' && recovery)}
              >
                {step === 'verify' ? t('auth.mfa.verify') : t('auth.mfa.confirm')}
              </Button>
              <div className="flex items-center justify-between text-2xs">
                {step === 'verify' ? (
                  <button
                    type="button"
                    className="text-signal hover:underline"
                    onClick={() => {
                      setRecovery(!recovery)
                      setCode('')
                      setError(null)
                    }}
                  >
                    {recovery ? t('auth.mfa.useApp') : t('auth.mfa.useRecovery')}
                  </button>
                ) : (
                  <span />
                )}
                <button
                  type="button"
                  className="text-ink-faint hover:text-ink"
                  onClick={() => backToPassword(null)}
                >
                  {t('auth.mfa.back')}
                </button>
              </div>
            </form>
          )}

          {step === 'codes' && pending && (
            <RecoveryCodes
              codes={pending.recovery_codes}
              account={email}
              onDone={() => {
                completeLogin(pending)
                navigate('/app')
              }}
            />
          )}

          {step === 'password' && (
            <form onSubmit={handleSubmit} className="space-y-4">
              <Field label={t('auth.email')} required>
                <Input
                  type="email"
                  value={email}
                  onChange={(event) => setEmail(event.target.value)}
                  autoComplete="username"
                  required
                />
              </Field>
              <Field label={t('auth.password')} required>
                <Input
                  type="password"
                  value={password}
                  onChange={(event) => setPassword(event.target.value)}
                  autoComplete="current-password"
                  minLength={8}
                  required
                />
              </Field>
              <Button type="submit" variant="primary" className="w-full" loading={loading}>
                {t('auth.submit')}
              </Button>
            </form>
          )}

          {step === 'password' && sso?.enabled && (
            <div className="space-y-3">
              <div className="flex items-center gap-2 text-2xs text-ink-faint">
                <span className="h-px flex-1 bg-line" />
                {t('enterprise.sso.or')}
                <span className="h-px flex-1 bg-line" />
              </div>
              <Button
                variant="secondary"
                className="w-full"
                onClick={() => {
                  // Full-page redirect: the flow runs on the server side (PKCE).
                  window.location.assign(`${API_BASE}/v1/auth/oidc/login`)
                }}
              >
                <KeyRound className="h-3.5 w-3.5" />
                {t('enterprise.sso.button', {
                  provider: sso.provider_name || t('enterprise.sso.defaultProvider'),
                })}
              </Button>
            </div>
          )}

          {/* Visible language picker: without a preference the browser language is used
              (i18n/index.ts), but the user must be able to change it before sign-in. */}
          <div className="flex items-center justify-between gap-2 border-t border-line pt-4">
            <span className="text-2xs text-ink-faint">{t('insights.login.language')}</span>
            <LanguageSwitcher />
          </div>
        </PanelBody>
      </Panel>
    </div>
  )
}
