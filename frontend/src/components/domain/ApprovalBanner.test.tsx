import { screen, waitFor, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { beforeEach, describe, expect, it, vi } from 'vitest'
import { ApprovalBanner, PendingApproval } from './ApprovalBanner'
import { apiError, stubApi, type RecordedCall } from './lifecycle.testing'
import { useToastStore } from '@/components/ui/feedback'
import i18n from '@/i18n'
import type { ApprovalRequest, User } from '@/lib/types'
import { useAuthStore } from '@/store/auth'
import { renderWithProviders } from '@/test/utils'

const t = (key: string, options?: Record<string, unknown>) => i18n.t(key, options)

const REQUESTER = {
  id: 'u-requester',
  email: 'arastirmaci@example.com',
  display_name: 'Arastirmaci',
  is_active: true,
  last_login_at: null,
  roles: ['researcher'],
} as User

const APPROVER = {
  ...REQUESTER,
  id: 'u-approver',
  email: 'onay@example.com',
  permissions: {
    global: [],
    all_projects: [],
    projects: { p1: ['project:read', 'model:approve'] },
    read_only: false,
  },
} as User

function request(overrides: Partial<ApprovalRequest> = {}): ApprovalRequest {
  return {
    id: 'a1',
    project_id: 'p1',
    action: 'model_version.promote',
    object_type: 'model_version',
    object_id: 'v1abcdef-0000',
    payload: { override_reason: 'Gold set hafta sonu guncellenecek', config: {} },
    status: 'pending',
    requested_by: REQUESTER.email,
    requested_by_id: REQUESTER.id,
    decided_by: null,
    decided_at: null,
    decision_note: null,
    result: {},
    created_at: '2026-10-24T09:00:00Z',
    ...overrides,
  }
}

const lastToast = () => useToastStore.getState().toasts.at(-1)

describe('ApprovalBanner: requests on the version page', () => {
  beforeEach(() => {
    vi.unstubAllGlobals()
    useAuthStore.setState({ user: APPROVER, isReady: true })
  })

  it("the version's pending requests are listed with their justification", async () => {
    const { calls } = stubApi({ 'GET /v1/approval-requests': [request()] })
    renderWithProviders(<ApprovalBanner projectId="p1" versionId="v1abcdef-0000" />)
    expect(
      await screen.findByText(t('enterprise.approvals.pendingTitle.model_version.promote')),
    ).toBeInTheDocument()
    expect(screen.getByText(/Gold set hafta sonu guncellenecek/)).toBeInTheDocument()
    const query = calls[0]!.query
    expect(query.get('project_id')).toBe('p1')
    expect(query.get('object_id')).toBe('v1abcdef-0000')
  })

  it('if the latest request failed its reason is shown; not shown if a later request was executed', async () => {
    stubApi({
      'GET /v1/approval-requests': [
        request({ id: 'a2', status: 'failed', result: { message: 'Dosya eksik: veri kaynagi.' } }),
        request({ id: 'a1', status: 'executed' }),
      ],
    })
    const first = renderWithProviders(<ApprovalBanner projectId="p1" versionId="v1" />)
    expect(await screen.findByText(t('enterprise.approvals.failedTitle'))).toBeInTheDocument()
    expect(screen.getByText('Dosya eksik: veri kaynagi.')).toBeInTheDocument()
    first.unmount()

    const { calls } = stubApi({
      'GET /v1/approval-requests': [
        request({ id: 'a3', status: 'executed' }),
        request({ id: 'a2', status: 'failed', result: { message: 'Eski hata' } }),
      ],
    })
    const { container } = renderWithProviders(<ApprovalBanner projectId="p1" versionId="v1" />)
    await waitFor(() => expect(calls).toHaveLength(1))
    await new Promise((resolve) => setTimeout(resolve, 10))
    expect(container).toBeEmptyDOMElement()
    expect(screen.queryByText('Eski hata')).toBeNull()
  })
})

describe('PendingApproval: decision and cancel', () => {
  beforeEach(() => {
    vi.unstubAllGlobals()
    useToastStore.setState({ toasts: [] })
  })

  it('the approver approves with a note: the request is sent, a notification appears, the dialog closes', async () => {
    useAuthStore.setState({ user: APPROVER, isReady: true })
    const { calls } = stubApi({ 'POST /v1/approval-requests/a1/approve': request() })
    renderWithProviders(<PendingApproval item={request()} showObject />)
    // The short form of the id is shown.
    expect(screen.getByText('v1abcdef')).toBeInTheDocument()
    await userEvent.click(screen.getByRole('button', { name: t('enterprise.approvals.approve') }))
    const dialog = await screen.findByRole('dialog', {
      name: t('enterprise.approvals.approveTitle'),
    })
    await userEvent.type(within(dialog).getByRole('textbox'), 'Kapi yeniden degerlendirilsin')
    await userEvent.click(
      within(dialog).getByRole('button', { name: t('enterprise.approvals.approveAndRun') }),
    )
    await waitFor(() =>
      expect(lastToast()).toMatchObject({ tone: 'ok', title: t('enterprise.approvals.approved') }),
    )
    expect(calls.find((call) => call.path === '/v1/approval-requests/a1/approve')?.body).toEqual({
      note: 'Kapi yeniden degerlendirilsin',
    })
    expect(screen.queryByRole('dialog')).toBeNull()
  })

  it('the approve dialog closes with Escape and no decision is sent', async () => {
    useAuthStore.setState({ user: APPROVER, isReady: true })
    const { calls } = stubApi({})
    renderWithProviders(<PendingApproval item={request()} />)
    await userEvent.click(screen.getByRole('button', { name: t('enterprise.approvals.approve') }))
    await screen.findByRole('dialog', { name: t('enterprise.approvals.approveTitle') })
    await userEvent.keyboard('{Escape}')
    expect(screen.queryByRole('dialog')).toBeNull()
    expect(calls.some((call) => call.method === 'POST')).toBe(false)
  })

  it('a rejection is sent with a reason; cancelling sends no request', async () => {
    useAuthStore.setState({ user: APPROVER, isReady: true })
    const { calls } = stubApi({ 'POST /v1/approval-requests/a1/reject': request() })
    renderWithProviders(<PendingApproval item={request()} />)
    await userEvent.click(screen.getByRole('button', { name: t('enterprise.approvals.reject') }))
    let dialog = await screen.findByRole('dialog', { name: t('enterprise.approvals.rejectTitle') })
    await userEvent.click(within(dialog).getByRole('button', { name: t('app.cancel') }))
    expect(screen.queryByRole('dialog')).toBeNull()
    expect(calls.some((call: RecordedCall) => call.method === 'POST')).toBe(false)

    await userEvent.click(screen.getByRole('button', { name: t('enterprise.approvals.reject') }))
    dialog = await screen.findByRole('dialog', { name: t('enterprise.approvals.rejectTitle') })
    await userEvent.type(within(dialog).getByRole('textbox'), 'Veri kaynagi yazilmamis.')
    await userEvent.click(
      within(dialog).getByRole('button', { name: t('enterprise.approvals.reject') }),
    )
    await waitFor(() =>
      expect(lastToast()).toMatchObject({ tone: 'ok', title: t('enterprise.approvals.rejected') }),
    )
    expect(calls.find((call) => call.path === '/v1/approval-requests/a1/reject')?.body).toEqual({
      note: 'Veri kaynagi yazilmamis.',
    })
  })

  it("if the gate fails at approval time the server's reason is reported", async () => {
    useAuthStore.setState({ user: APPROVER, isReady: true })
    stubApi({
      'POST /v1/approval-requests/a1/approve': apiError(
        409,
        'gate_failed_for_test',
        'Terfi kapisi: gold set skoru dustu.',
      ),
    })
    renderWithProviders(<PendingApproval item={request()} />)
    await userEvent.click(screen.getByRole('button', { name: t('enterprise.approvals.approve') }))
    const dialog = await screen.findByRole('dialog')
    await userEvent.click(
      within(dialog).getByRole('button', { name: t('enterprise.approvals.approveAndRun') }),
    )
    await waitFor(() =>
      expect(lastToast()).toMatchObject({
        tone: 'danger',
        title: 'Terfi kapisi: gold set skoru dustu.',
      }),
    )
    // The dialog closes; the reason shows in the notification (not hidden behind the dialog).
    expect(screen.queryByRole('dialog')).toBeNull()
  })

  it('the requester cancels their request; success and rejection are reported', async () => {
    useAuthStore.setState({ user: REQUESTER, isReady: true })
    let refuse = true
    const { calls } = stubApi({
      'POST /v1/approval-requests/a1/cancel': () =>
        refuse ? apiError(409, 'already_decided_for_test', 'Istek zaten karara baglandi.') : {},
    })
    renderWithProviders(<PendingApproval item={request()} />)
    expect(screen.getByText(t('enterprise.approvals.waitingForOther'))).toBeInTheDocument()
    const cancel = screen.getByRole('button', { name: t('enterprise.approvals.cancel') })
    await userEvent.click(cancel)
    await waitFor(() =>
      expect(lastToast()).toMatchObject({
        tone: 'danger',
        title: 'Istek zaten karara baglandi.',
      }),
    )

    refuse = false
    await userEvent.click(cancel)
    await waitFor(() =>
      expect(lastToast()).toMatchObject({ tone: 'ok', title: t('enterprise.approvals.cancelled') }),
    )
    expect(calls.filter((call) => call.path === '/v1/approval-requests/a1/cancel')).toHaveLength(2)
  })
})
