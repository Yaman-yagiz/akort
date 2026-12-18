import { Copy, KeyRound, Plus, Trash2 } from 'lucide-react'
import { useState } from 'react'
import { useTranslation } from 'react-i18next'
import {
  Alert,
  Badge,
  Button,
  Code,
  Dialog,
  EmptyState,
  Field,
  Input,
  LoadingPanel,
  NumberField,
  Panel,
  PanelHeader,
  Switch,
  toast,
} from '@/components/ui'
import { DataTable } from '@/components/ui/table'
import {
  useApiTokenScopes,
  useApiTokens,
  useCreateApiToken,
  useRevokeApiToken,
} from '@/hooks/enterprise'
import { ApiError } from '@/lib/api'
import { copyText } from '@/lib/clipboard'
import { formatDateTime } from '@/lib/format'
import { tokenScopeText } from '@/lib/serverText'
import type { ApiTokenCreated, ApiTokenInfo } from '@/lib/types'
import { useAuthStore } from '@/store/auth'
import { ConfirmDeleteDialog } from './ConfirmDialog'

/**
 * Scoped tokens for CI and scripts.
 *
 * A token is shown ONLY ONCE after it is created: the server stores only its
 * hash and never returns it again. When the dialog closes the token is also
 * cleared from memory; leaving an "I'll copy it later" path pushes the user
 * to lose the token or take a screenshot of it.
 */
export function ApiTokensPanel() {
  const { t } = useTranslation()
  // A read-only account (viewer, auditor) only gets read-scoped tokens.
  const isViewerOnly = useAuthStore((state) =>
    state.user?.permissions ? state.user.permissions.read_only : !state.hasRole('researcher'),
  )
  const { data: tokens, isLoading } = useApiTokens()
  const { data: scopes } = useApiTokenScopes()
  const create = useCreateApiToken()
  const revoke = useRevokeApiToken()

  const [open, setOpen] = useState(false)
  const [name, setName] = useState('')
  const [selected, setSelected] = useState<string[]>(['read'])
  const [days, setDays] = useState(90)
  const [error, setError] = useState<string | null>(null)
  const [created, setCreated] = useState<ApiTokenCreated | null>(null)
  const [toRevoke, setToRevoke] = useState<ApiTokenInfo | null>(null)

  function reset() {
    setOpen(false)
    setName('')
    setSelected(['read'])
    setDays(90)
    setError(null)
  }

  async function submit() {
    setError(null)
    try {
      const result = await create.mutateAsync({
        name: name.trim(),
        scopes: selected,
        lifetime_days: days,
      })
      reset()
      setCreated(result)
    } catch (exception) {
      setError(exception instanceof ApiError ? exception.message : t('errors.unknown'))
    }
  }

  async function confirmRevoke(confirmName: string) {
    if (!toRevoke) return
    try {
      await revoke.mutateAsync({ id: toRevoke.id, confirmName })
      setToRevoke(null)
      toast('ok', t('enterprise.tokens.revoked'))
    } catch (exception) {
      toast('danger', exception instanceof ApiError ? exception.message : t('errors.unknown'))
    }
  }

  const rows = tokens ?? []

  return (
    <Panel>
      <PanelHeader
        title={t('enterprise.tokens.title')}
        description={t('enterprise.tokens.subtitle')}
        actions={
          <Button size="sm" variant="secondary" onClick={() => setOpen(true)}>
            <Plus className="h-3.5 w-3.5" />
            {t('enterprise.tokens.create')}
          </Button>
        }
      />
      {isLoading ? (
        <LoadingPanel rows={2} className="m-4" />
      ) : (
        <DataTable
          empty={
            <EmptyState
              icon={KeyRound}
              title={t('enterprise.tokens.emptyTitle')}
              description={t('enterprise.tokens.emptyBody')}
            />
          }
          rows={rows}
          rowKey={(row) => row.id}
          columns={[
            {
              key: 'name',
              header: t('enterprise.tokens.name'),
              cell: (row: ApiTokenInfo) => (
                <div className="min-w-0">
                  <p className="truncate text-ink">{row.name}</p>
                  <Code className="text-2xs">{row.prefix}…</Code>
                </div>
              ),
            },
            {
              key: 'scopes',
              header: t('enterprise.tokens.scopes'),
              cell: (row: ApiTokenInfo) => (
                <span className="flex flex-wrap gap-1">
                  {row.scopes.map((scope) => (
                    <Badge key={scope} tone="outline">
                      {scope}
                    </Badge>
                  ))}
                </span>
              ),
            },
            {
              key: 'state',
              header: t('infrastructure.status'),
              cell: (row: ApiTokenInfo) =>
                row.active ? (
                  <Badge tone="ok">{t('enterprise.tokens.active')}</Badge>
                ) : (
                  <Badge tone="neutral">
                    {row.revoked_at
                      ? t('enterprise.tokens.revokedState')
                      : t('enterprise.tokens.expired')}
                  </Badge>
                ),
            },
            {
              key: 'expires',
              header: t('enterprise.tokens.expires'),
              cell: (row: ApiTokenInfo) => (
                <span className="text-2xs">{formatDateTime(row.expires_at)}</span>
              ),
            },
            {
              key: 'used',
              header: t('enterprise.tokens.lastUsed'),
              cell: (row: ApiTokenInfo) => (
                <span className="text-2xs">
                  {row.last_used_at
                    ? formatDateTime(row.last_used_at)
                    : t('enterprise.tokens.never')}
                </span>
              ),
            },
            {
              key: 'actions',
              header: '',
              align: 'right',
              cell: (row: ApiTokenInfo) =>
                row.active ? (
                  <Button
                    size="icon"
                    variant="ghost"
                    className="text-danger hover:bg-danger/10"
                    aria-label={t('enterprise.tokens.revoke')}
                    title={t('enterprise.tokens.revoke')}
                    onClick={() => setToRevoke(row)}
                  >
                    <Trash2 className="h-4 w-4" />
                  </Button>
                ) : null,
            },
          ]}
        />
      )}

      <Dialog
        open={open}
        onClose={reset}
        title={t('enterprise.tokens.create')}
        description={t('enterprise.tokens.createHint')}
        footer={
          <>
            <Button variant="ghost" onClick={reset}>
              {t('app.cancel')}
            </Button>
            <Button
              variant="primary"
              loading={create.isPending}
              disabled={!name.trim() || selected.length === 0}
              onClick={() => void submit()}
            >
              {t('app.create')}
            </Button>
          </>
        }
      >
        <div className="space-y-4">
          {error && <Alert tone="danger">{error}</Alert>}
          <Field
            label={t('enterprise.tokens.name')}
            hint={t('enterprise.tokens.nameHint')}
            required
          >
            <Input value={name} maxLength={120} onChange={(event) => setName(event.target.value)} />
          </Field>
          <fieldset className="space-y-2">
            <legend className="mb-1 text-xs font-medium text-ink-muted">
              {t('enterprise.tokens.scopes')}
            </legend>
            {(scopes?.scopes ?? []).map((scope) => {
              // A viewer's token cannot carry more permissions than the role; the server
              // rejects it too, and not offering the option at all is more honest.
              const locked = isViewerOnly && scope.key !== 'read'
              return (
                <Switch
                  key={scope.key}
                  label={<Code>{scope.key}</Code>}
                  description={
                    locked ? t('enterprise.tokens.viewerLimited') : tokenScopeText(scope)
                  }
                  checked={selected.includes(scope.key)}
                  disabled={locked}
                  onChange={(event) =>
                    setSelected((current) =>
                      event.target.checked
                        ? [...current, scope.key]
                        : current.filter((key) => key !== scope.key),
                    )
                  }
                />
              )
            })}
          </fieldset>
          <Field label={t('enterprise.tokens.lifetime')} hint={t('enterprise.tokens.lifetimeHint')}>
            {/* NumberField does not take the Field's id; without the label the field
                had no name in screen readers. */}
            <NumberField
              value={days}
              min={1}
              max={scopes?.max_lifetime_days ?? 365}
              step={1}
              onValueChange={(value) => setDays(Math.round(value))}
              aria-label={t('enterprise.tokens.lifetime')}
            />
          </Field>
          <Alert tone="info">{t('enterprise.tokens.neverAdmin')}</Alert>
        </div>
      </Dialog>

      <Dialog
        open={created !== null}
        onClose={() => setCreated(null)}
        title={t('enterprise.tokens.createdTitle')}
        footer={
          <Button variant="primary" onClick={() => setCreated(null)}>
            {t('enterprise.tokens.savedIt')}
          </Button>
        }
      >
        {created && (
          <div className="space-y-3">
            <Alert tone="warn">{t('enterprise.tokens.shownOnce')}</Alert>
            <div className="flex items-center gap-2">
              <Code className="min-w-0 flex-1 select-all break-all">{created.token}</Code>
              <Button
                size="icon"
                variant="secondary"
                aria-label={t('app.copy')}
                title={t('app.copy')}
                onClick={async () => {
                  if (await copyText(created.token)) toast('ok', t('app.copied'))
                  else toast('warn', t('app.copyFailed'))
                }}
              >
                <Copy className="h-4 w-4" />
              </Button>
            </div>
            <p className="text-2xs text-ink-faint">
              {t('enterprise.tokens.usage')} <Code>{'Authorization: Bearer akt_…'}</Code>
            </p>
          </div>
        )}
      </Dialog>

      <ConfirmDeleteDialog
        open={toRevoke !== null}
        onClose={() => setToRevoke(null)}
        onConfirm={(confirmName) => void confirmRevoke(confirmName)}
        title={t('enterprise.tokens.revoke')}
        description={t('enterprise.tokens.revokeWarning')}
        expectedName={toRevoke?.name ?? ''}
        loading={revoke.isPending}
      />
    </Panel>
  )
}
