import { History, Plus, RefreshCw, Send, Trash2, Webhook } from 'lucide-react'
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
  Panel,
  PanelHeader,
  Select,
  Switch,
  toast,
} from '@/components/ui'
import { DataTable } from '@/components/ui/table'
import {
  useCreateWebhook,
  useDeleteWebhook,
  useRedeliver,
  useTestWebhook,
  useUpdateWebhook,
  useWebhookDeliveries,
  useWebhookEvents,
  useWebhooks,
} from '@/hooks/enterprise'
import { useProjects } from '@/hooks/queries'
import { ApiError } from '@/lib/api'
import { copyText } from '@/lib/clipboard'
import { formatDateTime } from '@/lib/format'
import type { WebhookDeliveryInfo, WebhookInfo } from '@/lib/types'
import { ConfirmDeleteDialog } from './ConfirmDialog'

const DELIVERY_TONE = {
  delivered: 'ok',
  retrying: 'warn',
  pending: 'neutral',
  failed: 'danger',
  skipped: 'neutral',
} as const

function randomSecret(): string {
  const bytes = new Uint8Array(24)
  crypto.getRandomValues(bytes)
  return Array.from(bytes, (b) => b.toString(16).padStart(2, '0')).join('')
}

/**
 * Event notifications (admin only).
 *
 * The signing secret and the full URL are stored encrypted on the server and are
 * NEVER SHOWN again; the list shows only a masked URL hint. The path of
 * Slack/Teams URLs is itself a secret.
 */
export function WebhooksPanel() {
  const { t } = useTranslation()
  const { data: hooks, isLoading } = useWebhooks()
  const { data: catalog } = useWebhookEvents()
  const { data: projects } = useProjects({ limit: 200 })
  const create = useCreateWebhook()
  const update = useUpdateWebhook()
  const remove = useDeleteWebhook()
  const test = useTestWebhook()

  const [open, setOpen] = useState(false)
  const [name, setName] = useState('')
  const [url, setUrl] = useState('')
  const [secret, setSecret] = useState('')
  // If the generated secret cannot be copied to the clipboard (HTTP) it is shown in the
  // field: otherwise the secret for the receiving side could never be seen.
  const [showSecret, setShowSecret] = useState(false)
  const [projectId, setProjectId] = useState('')
  const [events, setEvents] = useState<string[]>(['run.completed', 'run.failed'])
  const [error, setError] = useState<string | null>(null)
  const [historyFor, setHistoryFor] = useState<WebhookInfo | null>(null)
  const [toDelete, setToDelete] = useState<WebhookInfo | null>(null)

  const minSecret = catalog?.min_secret_length ?? 16
  const failToast = (exception: unknown) =>
    toast('danger', exception instanceof ApiError ? exception.message : t('errors.unknown'))
  const projectName = (id: string | null) =>
    id
      ? (projects?.items.find((p) => p.id === id)?.name ?? id.slice(0, 8))
      : t('enterprise.webhooks.allProjects')

  function reset() {
    setOpen(false)
    setName('')
    setUrl('')
    setSecret('')
    setShowSecret(false)
    setProjectId('')
    setEvents(['run.completed', 'run.failed'])
    setError(null)
  }

  async function submit() {
    setError(null)
    try {
      await create.mutateAsync({
        name: name.trim(),
        url: url.trim(),
        events,
        secret,
        project_id: projectId || null,
      })
      toast('ok', t('enterprise.webhooks.created'))
      reset()
    } catch (exception) {
      setError(exception instanceof ApiError ? exception.message : t('errors.unknown'))
    }
  }

  async function sendTest(hook: WebhookInfo) {
    try {
      await test.mutateAsync(hook.id)
      toast('ok', t('enterprise.webhooks.testQueued'))
      setHistoryFor(hook)
    } catch (exception) {
      toast('danger', exception instanceof ApiError ? exception.message : t('errors.unknown'))
    }
  }

  async function confirmDelete(confirmName: string) {
    if (!toDelete) return
    try {
      await remove.mutateAsync({ id: toDelete.id, confirmName })
      setToDelete(null)
      toast('ok', t('enterprise.webhooks.deleted'))
    } catch (exception) {
      toast('danger', exception instanceof ApiError ? exception.message : t('errors.unknown'))
    }
  }

  return (
    <Panel>
      <PanelHeader
        title={t('enterprise.webhooks.title')}
        description={t('enterprise.webhooks.subtitle')}
        actions={
          <Button size="sm" variant="secondary" onClick={() => setOpen(true)}>
            <Plus className="h-3.5 w-3.5" />
            {t('enterprise.webhooks.create')}
          </Button>
        }
      />
      {isLoading ? (
        <LoadingPanel rows={2} className="m-4" />
      ) : (
        <DataTable
          empty={
            <EmptyState
              icon={Webhook}
              title={t('enterprise.webhooks.emptyTitle')}
              description={t('enterprise.webhooks.emptyBody')}
            />
          }
          rows={hooks ?? []}
          rowKey={(row) => row.id}
          columns={[
            {
              key: 'name',
              header: t('enterprise.webhooks.name'),
              primary: true,
              cell: (row: WebhookInfo) => (
                <div className="min-w-0">
                  <p className="truncate text-ink">{row.name}</p>
                  <Code className="text-2xs">{row.url_hint}</Code>
                </div>
              ),
            },
            {
              key: 'scope',
              header: t('enterprise.webhooks.project'),
              cell: (row: WebhookInfo) => (
                <span className="text-xs">{projectName(row.project_id)}</span>
              ),
            },
            {
              key: 'events',
              header: t('enterprise.webhooks.events'),
              cell: (row: WebhookInfo) => (
                <span className="flex flex-wrap gap-1">
                  {row.events.map((event) => (
                    <Badge key={event} tone="outline">
                      {event}
                    </Badge>
                  ))}
                </span>
              ),
            },
            {
              key: 'last',
              header: t('enterprise.webhooks.lastDelivery'),
              cell: (row: WebhookInfo) =>
                row.last_delivery ? (
                  <Badge tone={DELIVERY_TONE[row.last_delivery.status]}>
                    {t(`enterprise.webhooks.status.${row.last_delivery.status}`)}
                  </Badge>
                ) : (
                  <span className="text-2xs text-ink-faint">—</span>
                ),
            },
            {
              key: 'active',
              header: t('enterprise.webhooks.active'),
              cell: (row: WebhookInfo) => (
                <Switch
                  aria-label={t('enterprise.webhooks.active')}
                  checked={row.is_active}
                  onChange={(event) =>
                    // A rejection (e.g. permission) used to be swallowed silently: the switch
                    // went back to its old state and the user never saw why.
                    void update
                      .mutateAsync({ id: row.id, is_active: event.target.checked })
                      .catch(failToast)
                  }
                />
              ),
            },
            {
              key: 'actions',
              header: '',
              align: 'right',
              cell: (row: WebhookInfo) => (
                <span className="flex justify-end gap-1">
                  <Button
                    size="icon"
                    variant="ghost"
                    aria-label={t('enterprise.webhooks.sendTest')}
                    title={t('enterprise.webhooks.sendTest')}
                    disabled={!row.is_active}
                    onClick={() => void sendTest(row)}
                  >
                    <Send className="h-4 w-4" />
                  </Button>
                  <Button
                    size="icon"
                    variant="ghost"
                    aria-label={t('enterprise.webhooks.history')}
                    title={t('enterprise.webhooks.history')}
                    onClick={() => setHistoryFor(row)}
                  >
                    <History className="h-4 w-4" />
                  </Button>
                  <Button
                    size="icon"
                    variant="ghost"
                    className="text-danger hover:bg-danger/10"
                    aria-label={t('enterprise.webhooks.delete')}
                    title={t('enterprise.webhooks.delete')}
                    onClick={() => setToDelete(row)}
                  >
                    <Trash2 className="h-4 w-4" />
                  </Button>
                </span>
              ),
            },
          ]}
        />
      )}

      <Dialog
        open={open}
        onClose={reset}
        size="lg"
        title={t('enterprise.webhooks.create')}
        footer={
          <>
            <Button variant="ghost" onClick={reset}>
              {t('app.cancel')}
            </Button>
            <Button
              variant="primary"
              loading={create.isPending}
              disabled={
                !name.trim() || !url.trim() || secret.length < minSecret || events.length === 0
              }
              onClick={() => void submit()}
            >
              {t('app.create')}
            </Button>
          </>
        }
      >
        <div className="space-y-4">
          {error && <Alert tone="danger">{error}</Alert>}
          <div className="grid gap-4 sm:grid-cols-2">
            <Field label={t('enterprise.webhooks.name')} required>
              <Input value={name} maxLength={120} onChange={(e) => setName(e.target.value)} />
            </Field>
            <Field
              label={t('enterprise.webhooks.project')}
              hint={t('enterprise.webhooks.projectHint')}
            >
              <Select value={projectId} onChange={(e) => setProjectId(e.target.value)}>
                <option value="">{t('enterprise.webhooks.allProjects')}</option>
                {(projects?.items ?? []).map((project) => (
                  <option key={project.id} value={project.id}>
                    {project.name}
                  </option>
                ))}
              </Select>
            </Field>
          </div>
          <Field
            label={t('enterprise.webhooks.url')}
            hint={t('enterprise.webhooks.urlHint')}
            required
          >
            <Input
              type="url"
              value={url}
              placeholder="https://hooks.example.com/akort"
              onChange={(e) => setUrl(e.target.value)}
            />
          </Field>
          <Field
            label={t('enterprise.webhooks.secret')}
            hint={t('enterprise.webhooks.secretHint', { count: minSecret })}
            required
          >
            <div className="flex gap-2">
              <Input
                type={showSecret ? 'text' : 'password'}
                autoComplete="new-password"
                value={secret}
                onChange={(e) => setSecret(e.target.value)}
              />
              <Button
                variant="secondary"
                onClick={async () => {
                  const value = randomSecret()
                  setSecret(value)
                  if (await copyText(value)) {
                    toast('ok', t('enterprise.webhooks.secretGenerated'))
                  } else {
                    setShowSecret(true)
                    toast('warn', t('enterprise.webhooks.secretGeneratedShown'))
                  }
                }}
              >
                {t('enterprise.webhooks.generate')}
              </Button>
            </div>
          </Field>
          <fieldset className="space-y-2">
            <legend className="mb-1 text-xs font-medium text-ink-muted">
              {t('enterprise.webhooks.events')}
            </legend>
            {(catalog?.events ?? []).map((event) => (
              <Switch
                key={event.key}
                label={<Code>{event.key}</Code>}
                description={t(`enterprise.webhooks.eventNames.${event.key.replace('.', '_')}`, {
                  defaultValue: event.description,
                })}
                checked={events.includes(event.key)}
                onChange={(e) =>
                  setEvents((current) =>
                    e.target.checked
                      ? [...current, event.key]
                      : current.filter((key) => key !== event.key),
                  )
                }
              />
            ))}
          </fieldset>
          <Alert tone="info" title={t('enterprise.webhooks.verifyTitle')}>
            <p>{t('enterprise.webhooks.verifyBody')}</p>
            <Code className="mt-1 block whitespace-pre-wrap text-2xs">
              {'expected = "v1=" + HMAC_SHA256(secret, timestamp + "." + body)\n' +
                'X-Akort-Signature == expected  &&  |now - X-Akort-Timestamp| < 300 s'}
            </Code>
          </Alert>
        </div>
      </Dialog>

      <DeliveryHistoryDialog hook={historyFor} onClose={() => setHistoryFor(null)} />

      <ConfirmDeleteDialog
        open={toDelete !== null}
        onClose={() => setToDelete(null)}
        onConfirm={(confirmName) => void confirmDelete(confirmName)}
        title={t('enterprise.webhooks.delete')}
        description={t('enterprise.webhooks.deleteWarning')}
        expectedName={toDelete?.name ?? ''}
        loading={remove.isPending}
      />
    </Panel>
  )
}

function DeliveryHistoryDialog({
  hook,
  onClose,
}: {
  hook: WebhookInfo | null
  onClose: () => void
}) {
  const { t } = useTranslation()
  const { data, isLoading } = useWebhookDeliveries(hook?.id ?? null)
  const redeliver = useRedeliver()

  return (
    <Dialog
      open={hook !== null}
      onClose={onClose}
      size="lg"
      title={t('enterprise.webhooks.historyTitle', { name: hook?.name ?? '' })}
      description={t('enterprise.webhooks.historyHint')}
    >
      {isLoading ? (
        <LoadingPanel rows={3} />
      ) : (
        <DataTable
          dense
          empty={<EmptyState icon={History} title={t('enterprise.webhooks.noDeliveries')} />}
          rows={data ?? []}
          rowKey={(row) => row.id}
          columns={[
            {
              key: 'event',
              header: t('enterprise.webhooks.event'),
              primary: true,
              cell: (row: WebhookDeliveryInfo) => <Code>{row.event}</Code>,
            },
            {
              key: 'status',
              header: t('infrastructure.status'),
              cell: (row: WebhookDeliveryInfo) => (
                <Badge tone={DELIVERY_TONE[row.status]}>
                  {t(`enterprise.webhooks.status.${row.status}`)}
                  {row.response_status ? ` · ${row.response_status}` : ''}
                </Badge>
              ),
            },
            {
              key: 'attempts',
              header: t('enterprise.webhooks.attempts'),
              align: 'right',
              cell: (row: WebhookDeliveryInfo) => row.attempts,
            },
            {
              key: 'error',
              header: t('enterprise.webhooks.error'),
              cell: (row: WebhookDeliveryInfo) => (
                <span className="text-2xs text-ink-muted">{row.error ?? '—'}</span>
              ),
            },
            {
              key: 'when',
              header: t('enterprise.webhooks.when'),
              cell: (row: WebhookDeliveryInfo) => (
                <span className="text-2xs">{formatDateTime(row.created_at)}</span>
              ),
            },
            {
              key: 'redeliver',
              header: '',
              align: 'right',
              cell: (row: WebhookDeliveryInfo) =>
                row.status === 'failed' && hook ? (
                  <Button
                    size="icon"
                    variant="ghost"
                    aria-label={t('enterprise.webhooks.redeliver')}
                    title={t('enterprise.webhooks.redeliver')}
                    onClick={() =>
                      void redeliver
                        .mutateAsync({ webhookId: hook.id, deliveryId: row.id })
                        .then(() => toast('ok', t('enterprise.webhooks.testQueued')))
                        // A rejection used to go uncaught: the click looked like it did nothing.
                        .catch((exception: unknown) =>
                          toast(
                            'danger',
                            exception instanceof ApiError ? exception.message : t('errors.unknown'),
                          ),
                        )
                    }
                  >
                    <RefreshCw className="h-4 w-4" />
                  </Button>
                ) : null,
            },
          ]}
        />
      )}
    </Dialog>
  )
}
