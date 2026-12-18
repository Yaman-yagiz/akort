import { fireEvent, screen, waitFor, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import AuditPage from './AuditPage'
import {
  apiError,
  signInAsResearcher,
  stubApi,
  type RecordedCall,
} from '@/components/domain/lifecycle.testing'
import { useToastStore } from '@/components/ui/feedback'
import i18n from '@/i18n'
import type { AuditLogEntry } from '@/lib/types'
import { useAuthStore } from '@/store/auth'
import { findRawKeys } from '@/test/rawKeys'
import { renderWithProviders } from '@/test/utils'

const t = (key: string, options?: Record<string, unknown>) => i18n.t(key, options)

const FACETS = {
  actions: [
    { value: 'auth.login', group: 'auth', count: 12 },
    { value: 'user.create', group: 'user', count: 0 },
    { value: 'custom.thing', group: 'custom', count: 2 },
  ],
  object_types: [{ value: 'user', count: 3 }],
  results: [],
}

function entry(overrides: Partial<AuditLogEntry> = {}): AuditLogEntry {
  return {
    id: 'log-1',
    ts: '2026-10-20T10:00:00Z',
    user_id: 'u-admin',
    actor_email: 'admin@example.com',
    action: 'auth.login',
    object_type: 'user',
    object_id: 'abcdef1234567890',
    project_id: null,
    ip: '10.0.0.7',
    user_agent: 'test',
    result: 'success',
    detail: { method: 'password' },
    ...overrides,
  }
}

function signInAsAdmin() {
  useAuthStore.setState({
    user: {
      id: 'u-admin',
      email: 'admin@example.com',
      display_name: 'Admin',
      is_active: true,
      last_login_at: null,
      roles: ['admin'],
    },
    isReady: true,
  })
}

function auditApi(routes: Record<string, unknown> = {}, items = [entry()], total = items.length) {
  return stubApi({
    'GET /v1/audit-logs/facets': FACETS,
    'GET /v1/audit-logs': (call: RecordedCall) => ({
      items,
      total,
      limit: Number(call.query.get('limit') ?? 50),
      offset: Number(call.query.get('offset') ?? 0),
    }),
    ...routes,
  })
}

const logQueries = (calls: RecordedCall[]) =>
  calls.filter((call) => call.path === '/v1/audit-logs').map((call) => call.query)

async function choose(label: string, option: string) {
  await userEvent.click(screen.getByRole('button', { name: label }))
  await userEvent.click(await screen.findByRole('option', { name: option }))
}

describe('AuditPage', () => {
  beforeEach(() => {
    vi.unstubAllGlobals()
    useToastStore.setState({ toasts: [] })
    signInAsAdmin()
  })

  it('a user without audit permission sees the forbidden state and no records are requested', async () => {
    signInAsResearcher()
    const { calls } = auditApi()
    renderWithProviders(<AuditPage />)
    // The unauthorised state replaces the page: its title is an h1.
    expect(
      screen.getByRole('heading', { level: 1, name: t('app.unauthorizedTitle') }),
    ).toBeInTheDocument()
    await new Promise((resolve) => setTimeout(resolve, 0))
    expect(calls).toHaveLength(0)
  })

  it('records are listed with translated action, object and result names', async () => {
    auditApi({}, [
      entry(),
      entry({
        id: 'log-2',
        action: 'custom.thing',
        actor_email: null,
        object_type: null,
        object_id: null,
        ip: null,
        result: 'denied',
        detail: {},
      }),
    ])
    renderWithProviders(<AuditPage />)

    const login = (await screen.findByText('auth.login', { selector: 'code' })).closest('tr')!
    expect(within(login).getByText(t('audit.actions.auth.login'))).toBeInTheDocument()
    expect(within(login).getByText(t('audit.objectTypes.user'))).toBeInTheDocument()
    expect(within(login).getByText('abcdef12')).toBeInTheDocument()
    expect(within(login).getByText(t('audit.results.success'))).toBeInTheDocument()
    expect(within(login).getByText('{"method":"password"}')).toBeInTheDocument()
    expect(within(login).getByText('10.0.0.7')).toBeInTheDocument()

    // An action without a translation is shown with its raw value; empty fields become a dash.
    const custom = screen.getByText('custom.thing', { selector: 'code' }).closest('tr')!
    expect(within(custom).getAllByText('custom.thing')).toHaveLength(2)
    expect(within(custom).getByText(t('audit.results.denied'))).toBeInTheDocument()
    expect(within(custom).getAllByText('—').length).toBeGreaterThanOrEqual(3)
    expect(findRawKeys().filter((key) => !['auth.login', 'custom.thing'].includes(key))).toEqual([])
  })

  it('filters are written into the server query and the page goes back to the start; clear resets them all', async () => {
    const { calls } = auditApi({}, [entry()], 120)
    renderWithProviders(<AuditPage />)
    await screen.findByText('auth.login', { selector: 'code' })

    // Server-side pagination: the next page sends a new request.
    await userEvent.click(screen.getAllByRole('button', { name: t('app.next') })[0]!)
    await waitFor(() => expect(logQueries(calls).at(-1)?.get('offset')).toBe('50'))

    await choose(t('audit.action'), `${t('audit.actions.auth.login')} (12)`)
    await waitFor(() => expect(logQueries(calls).at(-1)?.get('action')).toBe('auth.login'))
    expect(logQueries(calls).at(-1)?.get('offset')).toBe('0')

    await choose(t('audit.objectType'), `${t('audit.objectTypes.user')} (3)`)
    await choose(t('audit.result'), t('audit.results.denied'))
    fireEvent.change(screen.getByLabelText(t('audit.actor')), { target: { value: 'admin@' } })
    fireEvent.change(screen.getByLabelText(t('audit.since')), {
      target: { value: '2026-10-01T10:00' },
    })
    fireEvent.change(screen.getByLabelText(t('audit.until')), {
      target: { value: '2026-10-02T18:30' },
    })
    await waitFor(() => {
      const query = logQueries(calls).at(-1)!
      expect(Object.fromEntries(query)).toEqual({
        action: 'auth.login',
        object_type: 'user',
        result: 'denied',
        search: 'admin@',
        // datetime-local is local time; UTC goes to the server.
        since: new Date('2026-10-01T10:00').toISOString(),
        until: new Date('2026-10-02T18:30').toISOString(),
        limit: '50',
        offset: '0',
      })
    })

    await userEvent.click(screen.getByRole('button', { name: t('app.clear') }))
    await waitFor(() =>
      expect(Object.fromEntries(logQueries(calls).at(-1)!)).toEqual({ limit: '50', offset: '0' }),
    )
    expect(screen.getByLabelText(t('audit.actor'))).toHaveValue('')
    expect(screen.getByRole('button', { name: t('audit.action') })).toHaveTextContent(
      t('audit.allActions'),
    )

    // Changing the page size returns to the first page.
    await userEvent.selectOptions(screen.getByRole('combobox', { name: t('app.page') }), '100')
    await waitFor(() => expect(logQueries(calls).at(-1)?.get('limit')).toBe('100'))
    expect(logQueries(calls).at(-1)?.get('offset')).toBe('0')
  })

  describe('export', () => {
    const original = { create: URL.createObjectURL, revoke: URL.revokeObjectURL }
    let click: { mockRestore: () => void }
    let downloads: string[]
    let blobs: Blob[]

    beforeEach(() => {
      // jsdom does not provide `URL.createObjectURL` and does not support navigation.
      blobs = []
      downloads = []
      URL.createObjectURL = vi.fn((blob: Blob | MediaSource) => {
        blobs.push(blob as Blob)
        return 'blob:denetim'
      })
      URL.revokeObjectURL = vi.fn()
      click = vi.spyOn(HTMLAnchorElement.prototype, 'click').mockImplementation(function (
        this: HTMLAnchorElement,
      ) {
        downloads.push(this.download)
      })
    })
    afterEach(() => {
      click.mockRestore()
      URL.createObjectURL = original.create
      URL.revokeObjectURL = original.revoke
    })

    it('JSONL is downloaded with the action and date filter and a success notification appears', async () => {
      const { calls } = auditApi({
        'GET /v1/audit-logs/export': '{"action":"auth.login"}\n',
      })
      renderWithProviders(<AuditPage />)
      await screen.findByText('auth.login', { selector: 'code' })
      await choose(t('audit.action'), `${t('audit.actions.auth.login')} (12)`)
      fireEvent.change(screen.getByLabelText(t('audit.since')), {
        target: { value: '2026-10-01T10:00' },
      })
      await userEvent.click(screen.getByRole('button', { name: 'JSONL' }))

      await waitFor(() =>
        expect(useToastStore.getState().toasts.at(-1)).toMatchObject({
          tone: 'ok',
          title: t('enterprise.audit.exported'),
        }),
      )
      const request = calls.find((call) => call.path === '/v1/audit-logs/export')!
      expect(Object.fromEntries(request.query)).toEqual({
        format: 'jsonl',
        action: 'auth.login',
        since: new Date('2026-10-01T10:00').toISOString(),
      })
      expect(downloads).toHaveLength(1)
      expect(downloads[0]).toMatch(/^audit-[\d-]+\.jsonl$/)
      expect(blobs[0]?.type).toBe('application/x-ndjson')
      expect(URL.revokeObjectURL).toHaveBeenCalledWith('blob:denetim')
      expect(screen.getByRole('button', { name: 'CSV' })).toBeEnabled()
    })

    it("if CSV is rejected the server's reason is reported and no file is downloaded", async () => {
      auditApi({
        'GET /v1/audit-logs/export': apiError(
          400,
          'export_range_for_test',
          'Aralik cok genis; tarih secin.',
        ),
      })
      renderWithProviders(<AuditPage />)
      await screen.findByText('auth.login', { selector: 'code' })
      await userEvent.click(screen.getByRole('button', { name: 'CSV' }))
      await waitFor(() =>
        expect(useToastStore.getState().toasts.at(-1)).toMatchObject({
          tone: 'danger',
          title: 'Aralik cok genis; tarih secin.',
        }),
      )
      expect(downloads).toHaveLength(0)
      expect(screen.getByRole('button', { name: 'CSV' })).toBeEnabled()
      expect(screen.getByRole('button', { name: 'JSONL' })).toBeEnabled()
    })
  })

  it('if the list fails to load the server\'s reason is written; it does not say "you do not have permission"', async () => {
    auditApi({
      'GET /v1/audit-logs': apiError(503, 'audit_store_for_test', 'Denetim deposu yanit vermiyor.'),
    })
    renderWithProviders(<AuditPage />)
    expect(await screen.findByText('Denetim deposu yanit vermiyor.')).toBeInTheDocument()
    expect(screen.queryByText(t('errors.forbidden'))).toBeNull()
  })

  it('if the server rejects the permission a permission rejection is written', async () => {
    auditApi({
      'GET /v1/audit-logs': apiError(403, 'forbidden_for_test', 'yasak'),
    })
    renderWithProviders(<AuditPage />)
    expect(await screen.findByText(t('errors.forbidden'))).toBeInTheDocument()
  })
})
