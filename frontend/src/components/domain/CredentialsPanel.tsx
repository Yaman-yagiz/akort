import {
  AlertTriangle,
  CheckCircle2,
  CircleHelp,
  KeyRound,
  PlugZap,
  ShieldCheck,
  Trash2,
  XCircle,
} from 'lucide-react'
import { useState } from 'react'
import { useTranslation } from 'react-i18next'
import {
  Alert,
  Badge,
  Button,
  Code,
  Field,
  Input,
  Panel,
  PanelBody,
  PanelHeader,
  toast,
} from '@/components/ui'
import {
  useClearCredential,
  useCredentials,
  useSetCredential,
  useTestCredential,
} from '@/hooks/queries'
import { ApiError } from '@/lib/api'
import { formatDateTime } from '@/lib/format'
import type { CredentialCheck, CredentialStatus, CredentialTestResult } from '@/lib/types'
import { cn } from '@/lib/utils'
import { useAuthStore } from '@/store/auth'
import { ConfirmActionDialog } from './ConfirmDialog'

const HF_TOKEN = 'hf_token'
const HF_PUBLISH_TOKEN = 'hf_publish_token'
const KAGGLE_TOKEN = 'kaggle_token'

/**
 * Credentials. Hugging Face tokens (P8) are two SEPARATE tokens; the Kaggle
 * token is only used when importing private Kaggle datasets.
 *
 * - Download token: given only to jobs that download a model from a gated/private
 *   repo; read permission is enough and recommended.
 * - Publish token: given only to Hub publish jobs; needs write permission.
 *
 * A token cannot be read back after it is SAVED; the API only returns "is it set",
 * the masked last characters and the permission read from the Hub (read/write).
 * That is why the field always opens empty.
 */
export function CredentialsPanel() {
  const { t } = useTranslation()
  const { data } = useCredentials()
  const download = data?.find((row) => row.name === HF_TOKEN)
  const publish = data?.find((row) => row.name === HF_PUBLISH_TOKEN)
  const kaggle = data?.find((row) => row.name === KAGGLE_TOKEN)

  return (
    <Panel>
      <PanelHeader
        title={t('settings.credentials.title')}
        description={t('settings.credentials.subtitle')}
      />
      <PanelBody className="space-y-4">
        <div className="flex items-start gap-2 rounded-panel border border-line bg-surface-sunken px-3 py-2.5">
          <ShieldCheck className="mt-0.5 h-4 w-4 shrink-0 text-signal" aria-hidden />
          <p className="text-2xs leading-relaxed text-ink-muted">
            {t('settings.credentials.neverReturned')}
          </p>
        </div>
        <TokenSection
          name={HF_TOKEN}
          status={download}
          label={t('settings.credentials.hfToken')}
          hint={t('settings.credentials.hfTokenHint')}
          wrongScope={
            download?.token_scope === 'write' ? t('settings.credentials.downloadIsWrite') : null
          }
          clearText={t('settings.credentials.clearConfirm')}
          clearConsequence={t('settings.credentials.clearConsequence')}
        />
        <TokenSection
          name={HF_PUBLISH_TOKEN}
          status={publish}
          label={t('settings.credentials.publishToken')}
          hint={t('settings.credentials.publishTokenHint')}
          wrongScope={
            publish?.token_scope === 'read' ? t('settings.credentials.publishIsRead') : null
          }
          clearText={t('settings.credentials.publishClearConfirm')}
          clearConsequence={t('settings.credentials.publishClearConsequence')}
        />
        <TokenSection
          name={KAGGLE_TOKEN}
          status={kaggle}
          label={t('settings.credentials.kaggleToken')}
          hint={t('settings.credentials.kaggleTokenHint')}
          placeholder={t('settings.credentials.kagglePlaceholder')}
          wrongScope={null}
          clearText={t('settings.credentials.kaggleClearConfirm')}
          clearConsequence={t('settings.credentials.kaggleClearConsequence')}
        />
      </PanelBody>
    </Panel>
  )
}

function TokenSection({
  name,
  status,
  label,
  hint,
  placeholder,
  wrongScope,
  clearText,
  clearConsequence,
}: {
  name: string
  status: CredentialStatus | undefined
  label: string
  hint: string
  placeholder?: string
  wrongScope: string | null
  clearText: string
  clearConsequence: string
}) {
  const { t } = useTranslation()
  // Writing, deleting and testing a secret require `credentials:manage` (operator, admin).
  const isAdmin = useAuthStore((state) => state.can('credentials:manage', null))
  const setCredential = useSetCredential()
  const clearCredential = useClearCredential()
  const testCredential = useTestCredential()
  const [token, setToken] = useState('')
  const [confirmClear, setConfirmClear] = useState(false)
  // The last test result is kept only on this screen; it contains no token value.
  const [testResult, setTestResult] = useState<CredentialTestResult | null>(null)

  async function test() {
    try {
      setTestResult(await testCredential.mutateAsync(name))
    } catch (error) {
      toast('danger', error instanceof ApiError ? error.message : t('errors.unknown'))
    }
  }

  async function save() {
    try {
      await setCredential.mutateAsync({ name, token: token.trim() })
      setToken('')
      setTestResult(null)
      toast('ok', t('settings.credentials.saved'))
    } catch (error) {
      toast('danger', error instanceof ApiError ? error.message : t('errors.unknown'))
    }
  }

  async function clear() {
    try {
      await clearCredential.mutateAsync(name)
      setConfirmClear(false)
      setTestResult(null)
      toast('ok', t('settings.credentials.cleared'))
    } catch (error) {
      toast('danger', error instanceof ApiError ? error.message : t('errors.unknown'))
    }
  }

  return (
    <section aria-label={label} className="space-y-3 border-t border-line pt-4">
      <div className="flex flex-wrap items-center gap-2">
        <p className="text-xs font-medium text-ink">{label}</p>
        <Badge tone={status?.configured ? 'ok' : 'neutral'}>
          {status?.configured
            ? t('settings.credentials.configured')
            : t('settings.credentials.notConfigured')}
        </Badge>
        {status?.configured && status.token_scope && (
          <Badge tone={status.token_scope === 'write' ? 'signal' : 'neutral'}>
            {t(`settings.credentials.scope.${status.token_scope}`)}
          </Badge>
        )}
        {isAdmin && status?.configured && (
          <div className="ml-auto flex items-center gap-2">
            <Button
              size="sm"
              variant="secondary"
              title={t('settings.credentials.testHint')}
              loading={testCredential.isPending}
              onClick={() => void test()}
            >
              <PlugZap className="h-3.5 w-3.5" aria-hidden />
              {t('settings.credentials.test')}
            </Button>
            {/* Irreversible action: the warning and its result only in the confirm dialog. */}
            {status.source === 'managed' && (
              <Button
                size="sm"
                variant="danger"
                onClick={() => setConfirmClear(true)}
                disabled={clearCredential.isPending}
              >
                <Trash2 className="h-3.5 w-3.5" aria-hidden />
                {t('settings.credentials.clear')}
              </Button>
            )}
          </div>
        )}
      </div>

      {testResult && <TestResultView result={testResult} />}

      {wrongScope && <Alert tone="warn">{wrongScope}</Alert>}

      {status?.source === 'env' && <Alert tone="info">{t('settings.credentials.envNotice')}</Alert>}

      {status?.configured && (
        <div className="grid gap-x-6 gap-y-2 text-xs sm:grid-cols-3">
          <div>
            <p className="label-caps">{t('settings.credentials.storedHint')}</p>
            <p className="mt-0.5 font-mono text-ink">{status.hint ?? '—'}</p>
          </div>
          <div>
            <p className="label-caps">{t('hardware.measured.source')}</p>
            <p className="mt-0.5 text-ink">{t(`settings.credentials.sources.${status.source}`)}</p>
          </div>
          <div>
            <p className="label-caps">{t('settings.credentials.rotatedAt')}</p>
            <p className="mt-0.5 text-ink">
              {formatDateTime(status.rotated_at)}
              {status.rotated_by_email ? ` · ${status.rotated_by_email}` : ''}
            </p>
          </div>
        </div>
      )}

      <Field label={label} hint={hint}>
        <div className="flex gap-2">
          <Input
            type="password"
            autoComplete="off"
            spellCheck={false}
            placeholder={placeholder ?? t('settings.credentials.placeholder')}
            value={token}
            disabled={!isAdmin}
            onChange={(event) => setToken(event.target.value)}
          />
          <Button
            onClick={save}
            disabled={!isAdmin || token.trim().length === 0 || setCredential.isPending}
          >
            <KeyRound className="mr-1.5 h-3.5 w-3.5" aria-hidden />
            {status?.source === 'managed'
              ? t('settings.credentials.replace')
              : t('settings.credentials.save')}
          </Button>
        </div>
      </Field>

      {!isAdmin && (
        <p className="text-2xs text-ink-faint">{t('settings.credentials.writeRequiresAdmin')}</p>
      )}

      {status?.env_var && (
        <p className="text-2xs text-ink-faint">
          <Code>{status.env_var}</Code>
        </p>
      )}

      <ConfirmActionDialog
        open={confirmClear}
        onClose={() => setConfirmClear(false)}
        onConfirm={clear}
        title={t('settings.credentials.clearTitle', { label })}
        description={clearText}
        consequence={clearConsequence}
        confirmLabel={t('settings.credentials.clear')}
        loading={clearCredential.isPending}
      />
    </section>
  )
}

type Overall = 'ok' | 'okWithWarnings' | 'failed' | 'unknown'

function overall(result: CredentialTestResult): Overall {
  if (result.checks.some((check) => check.status === 'fail')) return 'failed'
  if (!result.ok || result.checks.every((check) => check.status === 'unknown')) return 'unknown'
  if (result.checks.some((check) => check.status === 'warn')) return 'okWithWarnings'
  return 'ok'
}

const OVERALL_TONE: Record<Overall, 'ok' | 'warn' | 'danger' | 'neutral'> = {
  ok: 'ok',
  okWithWarnings: 'warn',
  failed: 'danger',
  unknown: 'neutral',
}

const CHECK_ICON: Record<CredentialCheck['status'], { icon: typeof CheckCircle2; cls: string }> = {
  ok: { icon: CheckCircle2, cls: 'text-ok' },
  warn: { icon: AlertTriangle, cls: 'text-warn' },
  fail: { icon: XCircle, cls: 'text-danger' },
  unknown: { icon: CircleHelp, cls: 'text-ink-faint' },
}

/** Test result: each row is built in the UI language from the server's code. */
function TestResultView({ result }: { result: CredentialTestResult }) {
  const { t, i18n } = useTranslation()
  const state = overall(result)
  return (
    <div
      role="status"
      aria-label={t(`settings.credentials.testResult.${state}`)}
      className="space-y-2 rounded-panel border border-line bg-surface-sunken px-3 py-2.5"
    >
      <div className="flex flex-wrap items-center gap-2">
        <Badge tone={OVERALL_TONE[state]}>{t(`settings.credentials.testResult.${state}`)}</Badge>
        <span className="text-2xs text-ink-faint">
          {t('settings.credentials.testResult.checkedAt', {
            time: formatDateTime(result.checked_at),
          })}
        </span>
      </div>
      <ul className="space-y-1">
        {result.checks.map((check, index) => {
          const { icon: Icon, cls } = CHECK_ICON[check.status]
          const key = `credentialCheck.${check.code}`
          return (
            <li key={`${check.code}-${index}`} className="flex items-start gap-2 text-xs">
              <Icon className={cn('mt-0.5 h-3.5 w-3.5 shrink-0', cls)} aria-hidden />
              <span className="text-ink-muted">
                {i18n.exists(key)
                  ? String(t(key as never, { ...check.detail } as never))
                  : check.code}
              </span>
            </li>
          )
        })}
      </ul>
    </div>
  )
}
