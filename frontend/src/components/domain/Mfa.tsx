import { Copy, Download, ShieldCheck } from 'lucide-react'
import QRCode from 'qrcode'
import { useEffect, useState } from 'react'
import { useTranslation } from 'react-i18next'
import { useQueryClient } from '@tanstack/react-query'
import {
  Alert,
  Badge,
  Button,
  Checkbox,
  Dialog,
  Field,
  Input,
  Panel,
  PanelBody,
  PanelHeader,
  toast,
} from '@/components/ui'
import { useMfaStatus } from '@/hooks/queries'
import { api } from '@/lib/api'
import { copyText } from '@/lib/clipboard'
import { formatDateTime } from '@/lib/format'
import { codeReady, errorText } from '@/lib/mfa'
import type { MfaEnabledResponse, MfaSetup } from '@/lib/types'
import { useAuthStore } from '@/store/auth'

/**
 * Two-step verification (TOTP) UI parts: setup (QR + key), code field,
 * recovery codes and the Settings panel.
 *
 * The secret and the recovery codes come from the server ONLY in the setup
 * response; here too they are kept in memory and not written to storage.
 */

/** Warn when few recovery codes are left. */
const LOW_RECOVERY_CODES = 3

/** QR and the key to enter by hand. */
export function MfaSecretView({ setup }: { setup: MfaSetup }) {
  const { t } = useTranslation()
  const [qr, setQr] = useState<string | null>(null)
  useEffect(() => {
    let active = true
    QRCode.toDataURL(setup.otpauth_uri, { margin: 1, width: 192, errorCorrectionLevel: 'M' })
      .then((url) => active && setQr(url))
      .catch(() => active && setQr(null))
    return () => {
      active = false
    }
  }, [setup.otpauth_uri])
  // Readable: groups of four (apps accept a key with spaces).
  const grouped = setup.secret.match(/.{1,4}/g)?.join(' ') ?? setup.secret
  return (
    <div className="space-y-3">
      <p className="text-xs text-ink-muted">{t('auth.mfa.scan')}</p>
      <div className="flex justify-center">
        {qr ? (
          <img
            src={qr}
            alt={t('auth.mfa.qrAlt')}
            width={192}
            height={192}
            className="rounded-panel bg-white p-2"
            data-testid="mfa-qr"
          />
        ) : (
          <div className="h-48 w-48 rounded-panel bg-surface-sunken" />
        )}
      </div>
      <div className="space-y-1">
        <p className="text-2xs text-ink-faint">{t('auth.mfa.manual')}</p>
        <div className="flex items-center gap-2">
          <code
            className="flex-1 break-all rounded-sm border border-line bg-surface-sunken px-2 py-1.5 font-mono text-xs text-ink"
            data-testid="mfa-secret"
          >
            {grouped}
          </code>
          {/* This view is drawn INSIDE the code form: without a type the button
              submitted the form (an enable/sign-in request with an empty code and a
              "code invalid" error). */}
          <Button
            type="button"
            size="icon"
            variant="ghost"
            aria-label={t('auth.mfa.copySecret')}
            title={t('auth.mfa.copySecret')}
            onClick={async () => {
              // Over HTTP (office network) copying may not be available: it used to stay
              // silent and the user thought the key had been copied.
              if (await copyText(setup.secret)) toast('ok', t('auth.mfa.copied'))
              else toast('warn', t('app.copyFailed'))
            }}
          >
            <Copy className="h-4 w-4" />
          </Button>
        </div>
        <p className="text-2xs text-ink-faint">
          {t('auth.mfa.account', { issuer: setup.issuer, account: setup.account })}
        </p>
      </div>
    </div>
  )
}

/** Authenticator code or recovery code. */
export function MfaCodeField({
  value,
  onChange,
  recovery = false,
  autoFocus = false,
}: {
  value: string
  onChange: (value: string) => void
  recovery?: boolean
  autoFocus?: boolean
}) {
  const { t } = useTranslation()
  return (
    <Field
      label={recovery ? t('auth.mfa.recoveryCode') : t('auth.mfa.code')}
      hint={recovery ? t('auth.mfa.recoveryHint') : undefined}
      required
    >
      <Input
        value={value}
        onChange={(event) => onChange(event.target.value)}
        autoComplete="one-time-code"
        inputMode={recovery ? 'text' : 'numeric'}
        placeholder={recovery ? 'abcde-fghjk' : '123456'}
        maxLength={recovery ? 20 : 7}
        spellCheck={false}
        autoFocus={autoFocus}
        className="font-mono tracking-widest"
      />
    </Field>
  )
}

/** Recovery codes: shown once; cannot continue until saving them is confirmed. */
export function RecoveryCodes({
  codes,
  account,
  onDone,
  doneLabel,
}: {
  codes: string[]
  account: string
  onDone: () => void
  doneLabel?: string
}) {
  const { t } = useTranslation()
  const [saved, setSaved] = useState(false)
  const text = [t('auth.mfa.codesFileHeader', { account }), '', ...codes, ''].join('\n')
  return (
    <div className="space-y-3">
      <Alert tone="warn">{t('auth.mfa.codesSubtitle')}</Alert>
      <ul
        className="grid grid-cols-2 gap-1.5 rounded-panel border border-line bg-surface-sunken p-3 font-mono text-sm text-ink"
        data-testid="recovery-codes"
      >
        {codes.map((code) => (
          <li key={code}>{code}</li>
        ))}
      </ul>
      <div className="flex gap-2">
        <Button
          size="sm"
          variant="secondary"
          onClick={async () => {
            if (await copyText(codes.join('\n'))) toast('ok', t('auth.mfa.copied'))
            else toast('warn', t('app.copyFailed'))
          }}
        >
          <Copy className="h-3.5 w-3.5" aria-hidden />
          {t('auth.mfa.copyCodes')}
        </Button>
        <Button
          size="sm"
          variant="secondary"
          onClick={() => {
            const url = URL.createObjectURL(new Blob([text], { type: 'text/plain' }))
            const link = document.createElement('a')
            link.href = url
            link.download = 'akort-recovery-codes.txt'
            link.click()
            URL.revokeObjectURL(url)
          }}
        >
          <Download className="h-3.5 w-3.5" aria-hidden />
          {t('auth.mfa.downloadCodes')}
        </Button>
      </div>
      <Checkbox
        label={t('auth.mfa.saved')}
        checked={saved}
        onChange={(event) => setSaved(event.target.checked)}
      />
      <Button variant="primary" className="w-full" disabled={!saved} onClick={onDone}>
        {doneLabel ?? t('auth.mfa.continue')}
      </Button>
    </div>
  )
}

type Flow =
  | { kind: 'enable'; step: 'password' | 'code' | 'codes'; setup?: MfaSetup; codes?: string[] }
  | { kind: 'disable' }
  | { kind: 'regenerate'; codes?: string[] }
  | null

/** Settings > Account: two-step verification status and actions. */
export function MfaPanel() {
  const { t } = useTranslation()
  const client = useQueryClient()
  const user = useAuthStore((state) => state.user)
  const completeLogin = useAuthStore((state) => state.completeLogin)
  const { data: status } = useMfaStatus()
  const [flow, setFlow] = useState<Flow>(null)
  const [password, setPassword] = useState('')
  const [code, setCode] = useState('')
  const [recovery, setRecovery] = useState(false)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)

  const close = () => {
    setFlow(null)
    setPassword('')
    setCode('')
    setRecovery(false)
    setError(null)
  }
  const refresh = () => client.invalidateQueries({ queryKey: ['auth', 'mfa'] })

  async function run(action: () => Promise<void>) {
    setBusy(true)
    setError(null)
    try {
      await action()
    } catch (exception) {
      setError(errorText(exception, t('errors.unknown')))
    } finally {
      setBusy(false)
    }
  }

  if (!status) return null
  const remaining = status.recovery_codes_remaining

  return (
    <Panel>
      <PanelHeader
        title={t('settings.mfa.title')}
        description={t('settings.mfa.description')}
        actions={
          status.managed_by_idp ? null : status.enabled ? (
            <div className="flex gap-2">
              <Button size="sm" variant="secondary" onClick={() => setFlow({ kind: 'regenerate' })}>
                {t('settings.mfa.regenerate')}
              </Button>
              {!status.required && (
                <Button size="sm" variant="ghost" onClick={() => setFlow({ kind: 'disable' })}>
                  {t('settings.mfa.disable')}
                </Button>
              )}
            </div>
          ) : (
            <Button
              size="sm"
              variant="primary"
              onClick={() => setFlow({ kind: 'enable', step: 'password' })}
            >
              <ShieldCheck className="h-3.5 w-3.5" aria-hidden />
              {t('settings.mfa.enable')}
            </Button>
          )
        }
      />
      <PanelBody className="space-y-2 text-xs">
        {status.managed_by_idp ? (
          <p className="text-ink-muted">{t('settings.mfa.sso')}</p>
        ) : (
          <>
            <div className="flex flex-wrap items-center gap-2">
              <Badge tone={status.enabled ? 'ok' : 'neutral'} data-testid="mfa-state">
                {status.enabled ? t('settings.mfa.on') : t('settings.mfa.off')}
              </Badge>
              {status.required && <Badge tone="signal">{t('settings.mfa.required')}</Badge>}
              {status.enabled && status.enabled_at && (
                <span className="text-ink-faint">
                  {t('settings.mfa.since', { date: formatDateTime(status.enabled_at) })}
                </span>
              )}
            </div>
            {status.enabled && (
              <p className={remaining <= LOW_RECOVERY_CODES ? 'text-warn' : 'text-ink-muted'}>
                {t('settings.mfa.remaining', { count: remaining })}
                {remaining <= LOW_RECOVERY_CODES && ` ${t('settings.mfa.remainingLow')}`}
              </p>
            )}
          </>
        )}
      </PanelBody>

      {/* Enable: password -> QR + code -> recovery codes. */}
      <Dialog
        open={flow?.kind === 'enable'}
        onClose={() => {
          // Cannot be closed while the recovery codes are shown: the codes are not shown again.
          if (flow?.kind === 'enable' && flow.step === 'codes') return
          close()
        }}
        title={t('settings.mfa.enableTitle')}
      >
        {flow?.kind === 'enable' && (
          <div className="space-y-4">
            {error && <Alert tone="danger">{error}</Alert>}
            {flow.step === 'password' && (
              <form
                className="space-y-3"
                onSubmit={(event) => {
                  event.preventDefault()
                  void run(async () => {
                    const setup = await api.post<MfaSetup>('/v1/auth/mfa/setup', { password })
                    setPassword('')
                    setFlow({ kind: 'enable', step: 'code', setup })
                  })
                }}
              >
                <p className="text-xs text-ink-muted">{t('settings.mfa.passwordStep')}</p>
                <Field label={t('auth.password')} required>
                  <Input
                    type="password"
                    value={password}
                    autoComplete="current-password"
                    onChange={(event) => setPassword(event.target.value)}
                    autoFocus
                  />
                </Field>
                <Button
                  type="submit"
                  variant="primary"
                  className="w-full"
                  loading={busy}
                  disabled={password.length < 8}
                >
                  {t('auth.mfa.next')}
                </Button>
              </form>
            )}
            {flow.step === 'code' && flow.setup && (
              <form
                className="space-y-3"
                onSubmit={(event) => {
                  event.preventDefault()
                  void run(async () => {
                    const response = await api.post<MfaEnabledResponse>('/v1/auth/mfa/enable', {
                      code,
                    })
                    // The other sessions were closed; this session continues with the new token.
                    completeLogin(response)
                    setCode('')
                    setFlow({ kind: 'enable', step: 'codes', codes: response.recovery_codes })
                    void refresh()
                  })
                }}
              >
                <MfaSecretView setup={flow.setup} />
                <MfaCodeField value={code} onChange={setCode} autoFocus />
                <Button
                  type="submit"
                  variant="primary"
                  className="w-full"
                  loading={busy}
                  disabled={!codeReady(code, false)}
                >
                  {t('auth.mfa.confirm')}
                </Button>
              </form>
            )}
            {flow.step === 'codes' && flow.codes && (
              <RecoveryCodes
                codes={flow.codes}
                account={user?.email ?? ''}
                onDone={() => {
                  close()
                  toast('ok', t('settings.mfa.enabledToast'))
                }}
              />
            )}
          </div>
        )}
      </Dialog>

      {/* Disable: password + code. */}
      <Dialog
        open={flow?.kind === 'disable'}
        onClose={close}
        title={t('settings.mfa.disableTitle')}
        footer={
          <>
            <Button variant="ghost" onClick={close}>
              {t('app.cancel')}
            </Button>
            <Button
              variant="danger"
              loading={busy}
              disabled={password.length < 8 || !codeReady(code, recovery)}
              onClick={() =>
                void run(async () => {
                  await api.post('/v1/auth/mfa/disable', { password, code })
                  close()
                  toast('ok', t('settings.mfa.disabledToast'))
                  void refresh()
                })
              }
            >
              {t('settings.mfa.disable')}
            </Button>
          </>
        }
      >
        <div className="space-y-3">
          {error && <Alert tone="danger">{error}</Alert>}
          <p className="text-xs text-ink-muted">{t('settings.mfa.disableHint')}</p>
          <Field label={t('auth.password')} required>
            <Input
              type="password"
              value={password}
              autoComplete="current-password"
              onChange={(event) => setPassword(event.target.value)}
            />
          </Field>
          <MfaCodeField value={code} onChange={setCode} recovery={recovery} />
          <button
            type="button"
            className="text-2xs text-signal hover:underline"
            onClick={() => {
              setRecovery(!recovery)
              setCode('')
            }}
          >
            {recovery ? t('auth.mfa.useApp') : t('auth.mfa.useRecovery')}
          </button>
        </div>
      </Dialog>

      {/* New recovery codes: code -> new list. */}
      <Dialog
        open={flow?.kind === 'regenerate'}
        onClose={() => {
          if (flow?.kind === 'regenerate' && flow.codes) return
          close()
        }}
        title={t('settings.mfa.regenerateTitle')}
      >
        {flow?.kind === 'regenerate' && (
          <div className="space-y-3">
            {error && <Alert tone="danger">{error}</Alert>}
            {flow.codes ? (
              <RecoveryCodes
                codes={flow.codes}
                account={user?.email ?? ''}
                onDone={() => {
                  close()
                  void refresh()
                }}
              />
            ) : (
              <form
                className="space-y-3"
                onSubmit={(event) => {
                  event.preventDefault()
                  void run(async () => {
                    const response = await api.post<{ recovery_codes: string[] }>(
                      '/v1/auth/mfa/recovery-codes',
                      { code },
                    )
                    setCode('')
                    setFlow({ kind: 'regenerate', codes: response.recovery_codes })
                  })
                }}
              >
                <p className="text-xs text-ink-muted">{t('settings.mfa.regenerateHint')}</p>
                <MfaCodeField value={code} onChange={setCode} autoFocus />
                <Button
                  type="submit"
                  variant="primary"
                  className="w-full"
                  loading={busy}
                  disabled={!codeReady(code, false)}
                >
                  {t('settings.mfa.regenerate')}
                </Button>
              </form>
            )}
          </div>
        )}
      </Dialog>
    </Panel>
  )
}
