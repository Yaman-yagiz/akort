import { screen, waitFor, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { WebhooksPanel } from './WebhooksPanel'
import { useToastStore } from '@/components/ui/feedback'
import i18n from '@/i18n'
import type { WebhookDeliveryInfo, WebhookInfo } from '@/lib/types'
import { renderWithProviders } from '@/test/utils'
import {
  apiError,
  page,
  signInAsResearcher,
  stubApi,
  type RecordedCall,
} from '@/components/domain/lifecycle.testing'

const t = (key: string, options?: Record<string, unknown>) => i18n.t(key, options)

function mount() {
  stubApi({
    '/v1/webhooks': [],
    '/v1/webhooks/events': {
      events: [{ key: 'run.completed', description: 'bitti' }],
      signature: {
        header: 'X-Akort-Signature',
        timestamp_header: 'X-Akort-Timestamp',
        scheme: 'v1',
      },
      min_secret_length: 16,
    },
    '/v1/projects': page([]),
  })
  renderWithProviders(<WebhooksPanel />)
}

async function openAndGenerate() {
  await userEvent.click(
    await screen.findByRole('button', { name: t('enterprise.webhooks.create') }),
  )
  const dialog = await screen.findByRole('dialog')
  await userEvent.click(
    within(dialog).getByRole('button', { name: t('enterprise.webhooks.generate') }),
  )
  return dialog
}

function secretInput(dialog: HTMLElement): HTMLInputElement {
  return dialog.querySelector('input[autocomplete="new-password"]') as HTMLInputElement
}

describe('Webhook signing secret generation', () => {
  beforeEach(() => {
    signInAsResearcher()
    useToastStore.setState({ toasts: [] })
  })
  afterEach(() => {
    vi.unstubAllGlobals()
    Object.defineProperty(navigator, 'clipboard', { value: undefined, configurable: true })
  })

  it('stays hidden once copied to the clipboard and says "copied"', async () => {
    const writeText = vi.fn(async () => undefined)
    Object.defineProperty(navigator, 'clipboard', { value: { writeText }, configurable: true })
    mount()
    const dialog = await openAndGenerate()
    const input = secretInput(dialog)
    expect(writeText).toHaveBeenCalledWith(input.value)
    expect(input.value.length).toBeGreaterThanOrEqual(16)
    expect(input.type).toBe('password')
    expect(useToastStore.getState().toasts.at(-1)?.title).toBe(
      t('enterprise.webhooks.secretGenerated'),
    )
  })

  it('if it cannot be copied over HTTP the secret is shown in the field; does not say "copied"', async () => {
    Object.defineProperty(navigator, 'clipboard', { value: undefined, configurable: true })
    Object.defineProperty(document, 'execCommand', { value: () => false, configurable: true })
    mount()
    const dialog = await openAndGenerate()
    const input = secretInput(dialog)
    expect(input.type).toBe('text')
    expect(input.value.length).toBeGreaterThanOrEqual(16)
    const last = useToastStore.getState().toasts.at(-1)
    expect(last?.tone).toBe('warn')
    expect(last?.title).toBe(t('enterprise.webhooks.secretGeneratedShown'))
  })
})

/* ---------------------------- Management flows ---------------------------- */

const CATALOG = {
  events: [
    { key: 'run.completed', description: 'bitti' },
    { key: 'run.failed', description: 'dustu' },
    { key: 'gate.blocked', description: 'kapi' },
  ],
  signature: {
    header: 'X-Akort-Signature',
    timestamp_header: 'X-Akort-Timestamp',
    scheme: 'v1',
  },
  min_secret_length: 16,
}

const PROJECT = { id: '11111111-2222-3333-4444-555555555555', name: 'SOC loglari' }

function hook(overrides: Partial<WebhookInfo> = {}): WebhookInfo {
  return {
    id: 'wh-1',
    project_id: null,
    name: 'Slack kanali',
    url_hint: 'https://hooks.slack.com/…/abcd',
    events: ['run.completed'],
    is_active: true,
    created_at: '2026-10-01T10:00:00Z',
    last_delivery: null,
    ...overrides,
  }
}

const DELIVERIES: WebhookDeliveryInfo[] = [
  {
    id: 'd-1',
    event: 'run.failed',
    status: 'failed',
    attempts: 5,
    response_status: 500,
    error: 'zaman asimi',
    created_at: '2026-10-02T10:00:00Z',
    delivered_at: null,
  },
  {
    id: 'd-2',
    event: 'run.completed',
    status: 'delivered',
    attempts: 1,
    response_status: 200,
    error: null,
    created_at: '2026-10-02T11:00:00Z',
    delivered_at: '2026-10-02T11:00:01Z',
  },
]

function mountWith(hooks: WebhookInfo[], routes: Record<string, unknown> = {}) {
  const api = stubApi({
    'GET /v1/webhooks': () => hooks,
    '/v1/webhooks/events': CATALOG,
    '/v1/projects': page([PROJECT]),
    ...routes,
  })
  renderWithProviders(<WebhooksPanel />)
  return api
}

const lastToast = () => useToastStore.getState().toasts.at(-1)

describe('WebhooksPanel: management flows', () => {
  beforeEach(() => {
    vi.unstubAllGlobals()
    signInAsResearcher()
    useToastStore.setState({ toasts: [] })
  })

  it('an admin creates a webhook: correct request body, a notification appears, the list refreshes, the form resets', async () => {
    const hooks: WebhookInfo[] = []
    const { calls } = mountWith(hooks, {
      'POST /v1/webhooks': (call: RecordedCall) => {
        const body = call.body as { name: string; project_id: string | null; events: string[] }
        const created = hook({ name: body.name, project_id: body.project_id, events: body.events })
        hooks.push(created)
        return created
      },
    })
    expect(await screen.findByText(t('enterprise.webhooks.emptyTitle'))).toBeInTheDocument()

    await userEvent.click(screen.getByRole('button', { name: t('enterprise.webhooks.create') }))
    const dialog = await screen.findByRole('dialog')
    const create = within(dialog).getByRole('button', { name: t('app.create') })
    expect(create).toBeDisabled()

    await userEvent.type(within(dialog).getByLabelText(`${t('enterprise.webhooks.name')}*`), 'Ekip')
    await userEvent.click(
      within(dialog).getByRole('button', { name: t('enterprise.webhooks.project') }),
    )
    await userEvent.click(await screen.findByRole('option', { name: PROJECT.name }))
    await userEvent.type(
      within(dialog).getByLabelText(`${t('enterprise.webhooks.url')}*`),
      'https://hooks.example.com/x',
    )
    const secret = within(dialog).getByLabelText(`${t('enterprise.webhooks.secret')}*`)
    await userEvent.type(secret, 'kisa')
    // The secret must be at least 16 characters.
    expect(create).toBeDisabled()
    await userEvent.type(secret, '-ama-artik-yeterli')
    await userEvent.click(within(dialog).getByRole('switch', { name: /^run\.failed/ }))
    await userEvent.click(within(dialog).getByRole('switch', { name: /^gate\.blocked/ }))
    expect(create).toBeEnabled()
    await userEvent.click(create)

    await waitFor(() => expect(lastToast()?.title).toBe(t('enterprise.webhooks.created')))
    const created = calls.find((call) => call.method === 'POST' && call.path === '/v1/webhooks')
    expect(created?.body).toEqual({
      name: 'Ekip',
      url: 'https://hooks.example.com/x',
      events: ['run.completed', 'gate.blocked'],
      secret: 'kisa-ama-artik-yeterli',
      project_id: PROJECT.id,
    })
    expect(screen.queryByRole('dialog')).toBeNull()
    const row = (await screen.findByText('Ekip')).closest('tr')!
    expect(within(row).getByText(PROJECT.name)).toBeInTheDocument()
    expect(within(row).getByText('gate.blocked')).toBeInTheDocument()

    // The reopened form comes empty.
    await userEvent.click(screen.getByRole('button', { name: t('enterprise.webhooks.create') }))
    const again = await screen.findByRole('dialog')
    expect(within(again).getByLabelText(`${t('enterprise.webhooks.name')}*`)).toHaveValue('')
    expect(within(again).getByRole('switch', { name: /^run\.failed/ })).toHaveAttribute(
      'aria-checked',
      'true',
    )
    await userEvent.click(within(again).getByRole('button', { name: t('app.cancel') }))
    expect(screen.queryByRole('dialog')).toBeNull()
  })

  it('if creation is rejected the reason shows in the dialog and the input is kept', async () => {
    mountWith([], {
      'POST /v1/webhooks': apiError(422, 'webhook_target_blocked_for_test', 'Hedef adres engelli.'),
    })
    await userEvent.click(
      await screen.findByRole('button', { name: t('enterprise.webhooks.create') }),
    )
    const dialog = await screen.findByRole('dialog')
    await userEvent.type(within(dialog).getByLabelText(`${t('enterprise.webhooks.name')}*`), 'Ic')
    await userEvent.type(
      within(dialog).getByLabelText(`${t('enterprise.webhooks.url')}*`),
      'http://127.0.0.1/x',
    )
    await userEvent.type(
      within(dialog).getByLabelText(`${t('enterprise.webhooks.secret')}*`),
      '0123456789abcdef',
    )
    await userEvent.click(within(dialog).getByRole('button', { name: t('app.create') }))

    expect(await within(dialog).findByText('Hedef adres engelli.')).toBeInTheDocument()
    expect(within(dialog).getByLabelText(`${t('enterprise.webhooks.url')}*`)).toHaveValue(
      'http://127.0.0.1/x',
    )
    expect(lastToast()).toBeUndefined()
  })

  it('rows show the scope and last delivery status', async () => {
    mountWith([
      hook(),
      hook({
        id: 'wh-2',
        name: 'Proje kanali',
        project_id: PROJECT.id,
        last_delivery: DELIVERIES[0]!,
      }),
      hook({ id: 'wh-3', name: 'Eski proje', project_id: 'abcdef12-0000-0000-0000-000000000000' }),
    ])
    const global = (await screen.findByText('Slack kanali')).closest('tr')!
    expect(within(global).getByText(t('enterprise.webhooks.allProjects'))).toBeInTheDocument()
    const scoped = screen.getByText('Proje kanali').closest('tr')!
    expect(within(scoped).getByText(PROJECT.name)).toBeInTheDocument()
    expect(within(scoped).getByText(t('enterprise.webhooks.status.failed'))).toBeInTheDocument()
    // The short form of a project id not in the list is written.
    const orphan = screen.getByText('Eski proje').closest('tr')!
    expect(within(orphan).getByText('abcdef12')).toBeInTheDocument()
  })

  it('the active switch sends a PATCH; a rejection is shown with a notification', async () => {
    let refuse = false
    const { calls } = mountWith([hook()], {
      'PATCH /v1/webhooks/wh-1': () =>
        refuse
          ? apiError(403, 'permission_denied_for_test', 'Bu islem icin yetkiniz yok.')
          : hook({ is_active: false }),
    })
    const toggle = await screen.findByRole('switch', { name: t('enterprise.webhooks.active') })
    await userEvent.click(toggle)
    await waitFor(() =>
      expect(calls.find((call) => call.method === 'PATCH')).toMatchObject({
        path: '/v1/webhooks/wh-1',
        body: { is_active: false },
      }),
    )

    refuse = true
    await userEvent.click(toggle)
    await waitFor(() =>
      expect(lastToast()).toMatchObject({ tone: 'danger', title: 'Bu islem icin yetkiniz yok.' }),
    )
  })

  it('a test notification is queued and the delivery history opens; a failed delivery is resent', async () => {
    let redeliverFails = false
    const { calls } = mountWith([hook()], {
      'POST /v1/webhooks/wh-1/test': DELIVERIES[1],
      'GET /v1/webhooks/wh-1/deliveries': DELIVERIES,
      'POST /v1/webhooks/wh-1/deliveries/d-1/redeliver': () =>
        redeliverFails ? apiError(409, 'redeliver_for_test', 'Teslimat zaten kuyrukta.') : {},
    })
    await userEvent.click(
      await screen.findByRole('button', { name: t('enterprise.webhooks.sendTest') }),
    )
    const history = await screen.findByRole('dialog', {
      name: t('enterprise.webhooks.historyTitle', { name: 'Slack kanali' }),
    })
    expect(lastToast()).toMatchObject({ tone: 'ok', title: t('enterprise.webhooks.testQueued') })
    expect(
      calls.some((call) => call.method === 'POST' && call.path === '/v1/webhooks/wh-1/test'),
    ).toBe(true)

    const failed = (await within(history).findByText('zaman asimi')).closest('tr')!
    expect(
      within(failed).getByText(`${t('enterprise.webhooks.status.failed')} · 500`),
    ).toBeInTheDocument()
    const delivered = within(history)
      .getByText(`${t('enterprise.webhooks.status.delivered')} · 200`)
      .closest('tr')!
    // Only a failed delivery can be resent.
    expect(
      within(delivered).queryByRole('button', { name: t('enterprise.webhooks.redeliver') }),
    ).toBeNull()

    useToastStore.setState({ toasts: [] })
    await userEvent.click(
      within(failed).getByRole('button', { name: t('enterprise.webhooks.redeliver') }),
    )
    await waitFor(() =>
      expect(lastToast()).toMatchObject({ tone: 'ok', title: t('enterprise.webhooks.testQueued') }),
    )
    expect(
      calls.some(
        (call) =>
          call.method === 'POST' && call.path === '/v1/webhooks/wh-1/deliveries/d-1/redeliver',
      ),
    ).toBe(true)

    redeliverFails = true
    await userEvent.click(
      within(failed).getByRole('button', { name: t('enterprise.webhooks.redeliver') }),
    )
    await waitFor(() =>
      expect(lastToast()).toMatchObject({ tone: 'danger', title: 'Teslimat zaten kuyrukta.' }),
    )

    await userEvent.click(within(history).getByRole('button', { name: t('app.close') }))
    expect(screen.queryByRole('dialog')).toBeNull()
  })

  it('if the test notification is rejected a notification appears and the history does not open; an inactive webhook cannot be tested', async () => {
    mountWith([hook(), hook({ id: 'wh-2', name: 'Kapali', is_active: false })], {
      'POST /v1/webhooks/wh-1/test': apiError(429, 'rate_limited_for_test', 'Cok sik deneme.'),
    })
    const active = (await screen.findByText('Slack kanali')).closest('tr')!
    await userEvent.click(
      within(active).getByRole('button', { name: t('enterprise.webhooks.sendTest') }),
    )
    await waitFor(() =>
      expect(lastToast()).toMatchObject({ tone: 'danger', title: 'Cok sik deneme.' }),
    )
    expect(screen.queryByRole('dialog')).toBeNull()
    const inactive = screen.getByText('Kapali').closest('tr')!
    expect(
      within(inactive).getByRole('button', { name: t('enterprise.webhooks.sendTest') }),
    ).toBeDisabled()
  })

  it('the history button shows the empty state for a webhook without deliveries', async () => {
    mountWith([hook()], { 'GET /v1/webhooks/wh-1/deliveries': [] })
    await userEvent.click(
      await screen.findByRole('button', { name: t('enterprise.webhooks.history') }),
    )
    const history = await screen.findByRole('dialog')
    expect(
      await within(history).findByText(t('enterprise.webhooks.noDeliveries')),
    ).toBeInTheDocument()
  })

  it('cancelling the delete dialog does not delete the webhook', async () => {
    const { calls } = mountWith([hook()])
    await userEvent.click(
      await screen.findByRole('button', { name: t('enterprise.webhooks.delete') }),
    )
    const dialog = await screen.findByRole('dialog')
    await userEvent.click(within(dialog).getByRole('button', { name: t('app.cancel') }))
    expect(screen.queryByRole('dialog')).toBeNull()
    expect(calls.some((call) => call.path.endsWith('/delete'))).toBe(false)
  })

  it('delete: not confirmed until the name is typed, a notification after deletion; a rejection leaves the dialog open', async () => {
    const hooks = [hook()]
    let refuse = true
    const { calls } = mountWith(hooks, {
      'POST /v1/webhooks/wh-1/delete': () => {
        if (refuse) return apiError(409, 'webhook_busy_for_test', 'Teslimat suruyor.')
        hooks.splice(0, 1)
        return {}
      },
    })
    await userEvent.click(
      await screen.findByRole('button', { name: t('enterprise.webhooks.delete') }),
    )
    const dialog = await screen.findByRole('dialog', { name: t('enterprise.webhooks.delete') })
    const confirm = within(dialog).getByRole('button', { name: t('app.confirm') })
    expect(confirm).toBeDisabled()
    await userEvent.type(within(dialog).getByRole('textbox'), 'Slack kanali')
    await userEvent.click(confirm)

    await waitFor(() =>
      expect(lastToast()).toMatchObject({ tone: 'danger', title: 'Teslimat suruyor.' }),
    )
    expect(
      screen.getByRole('dialog', { name: t('enterprise.webhooks.delete') }),
    ).toBeInTheDocument()

    refuse = false
    await userEvent.click(confirm)
    await waitFor(() =>
      expect(lastToast()).toMatchObject({ tone: 'ok', title: t('enterprise.webhooks.deleted') }),
    )
    expect(calls.filter((call) => call.path === '/v1/webhooks/wh-1/delete').at(-1)?.body).toEqual({
      confirm_name: 'Slack kanali',
    })
    expect(screen.queryByRole('dialog')).toBeNull()
    expect(await screen.findByText(t('enterprise.webhooks.emptyTitle'))).toBeInTheDocument()
  })
})
