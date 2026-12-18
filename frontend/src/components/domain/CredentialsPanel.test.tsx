import { screen, waitFor, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { beforeEach, describe, expect, it, vi } from 'vitest'
import { CredentialsPanel } from './CredentialsPanel'
import { apiError, stubApi } from './lifecycle.testing'
import { useToastStore } from '@/components/ui/feedback'
import i18n from '@/i18n'
import { useAuthStore } from '@/store/auth'
import { findRawKeys } from '@/test/rawKeys'
import { renderWithProviders } from '@/test/utils'

const NOT_CONFIGURED = {
  name: 'hf_token',
  configured: false,
  source: 'none',
  hint: null,
  description: null,
  env_var: 'HF_TOKEN',
  rotated_at: null,
  rotated_by_email: null,
  editable: true,
  token_scope: null,
}

const CONFIGURED = {
  ...NOT_CONFIGURED,
  configured: true,
  source: 'managed',
  hint: '••••••••0123',
  rotated_at: '2026-09-19T00:00:00Z',
  rotated_by_email: 'admin@example.com',
  token_scope: 'read',
}

const PUBLISH_NONE = { ...NOT_CONFIGURED, name: 'hf_publish_token', env_var: null }

function stubFetch(
  rows: unknown[],
  onPut?: (url: string, body: unknown) => void,
  testResult?: unknown,
) {
  vi.stubGlobal(
    'fetch',
    vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = typeof input === 'string' ? input : input.toString()
      if (init?.method === 'POST' && url.endsWith('/test')) {
        return new Response(JSON.stringify(testResult), {
          status: 200,
          headers: { 'content-type': 'application/json' },
        })
      }
      if (init?.method === 'DELETE') {
        onPut?.(`DELETE ${url}`, null)
        return new Response(JSON.stringify({ ...NOT_CONFIGURED, name: 'hf_publish_token' }), {
          status: 200,
          headers: { 'content-type': 'application/json' },
        })
      }
      if (init?.method === 'PUT') {
        onPut?.(url, JSON.parse(String(init.body)))
        return new Response(JSON.stringify(CONFIGURED), {
          status: 200,
          headers: { 'content-type': 'application/json' },
        })
      }
      const payload = url.includes('/credentials') ? rows : { items: [], total: 0 }
      return new Response(JSON.stringify(payload), {
        status: 200,
        headers: { 'content-type': 'application/json' },
      })
    }),
  )
}

const downloadSection = () => screen.getByRole('region', { name: 'Hugging Face download token' })
const publishSection = () => screen.getByRole('region', { name: 'Hugging Face publish token' })
const kaggleSection = () => screen.getByRole('region', { name: 'Kaggle token' })
const KAGGLE_NONE = { ...NOT_CONFIGURED, name: 'kaggle_token', env_var: null }

describe('CredentialsPanel', () => {
  beforeEach(() => {
    vi.unstubAllGlobals()
    useAuthStore.setState({
      user: {
        id: 'u1',
        email: 'admin@example.com',
        display_name: 'Admin',
        is_active: true,
        last_login_at: null,
        roles: ['admin'],
      },
    })
  })

  it('two separate tokens: download and publish; fields are empty while not set', async () => {
    stubFetch([NOT_CONFIGURED, PUBLISH_NONE])
    renderWithProviders(<CredentialsPanel />)
    await waitFor(() =>
      expect(within(downloadSection()).getByText(/Not configured/)).toBeInTheDocument(),
    )
    expect(within(publishSection()).getByText(/Not configured/)).toBeInTheDocument()
    expect(within(downloadSection()).getByPlaceholderText('hf_...')).toHaveValue('')
    expect(within(publishSection()).getByPlaceholderText('hf_...')).toHaveValue('')
  })

  it('a saved token is never filled into the field; a masked hint and the permission are shown', async () => {
    stubFetch([CONFIGURED, PUBLISH_NONE])
    renderWithProviders(<CredentialsPanel />)
    const section = await waitFor(downloadSection)
    await waitFor(() => expect(within(section).getByText('••••••••0123')).toBeInTheDocument())
    expect(within(section).getByText('Read access')).toBeInTheDocument()
    expect(within(section).getByPlaceholderText('hf_...')).toHaveValue('')
  })

  it('the token input is a masked password field', async () => {
    stubFetch([NOT_CONFIGURED, PUBLISH_NONE])
    renderWithProviders(<CredentialsPanel />)
    await waitFor(downloadSection)
    for (const section of [downloadSection(), publishSection()]) {
      expect(within(section).getByPlaceholderText('hf_...')).toHaveAttribute('type', 'password')
    }
  })

  it('the save button is disabled with an empty field', async () => {
    stubFetch([NOT_CONFIGURED, PUBLISH_NONE])
    renderWithProviders(<CredentialsPanel />)
    await waitFor(() =>
      expect(within(downloadSection()).getByRole('button', { name: /Save token/ })).toBeDisabled(),
    )
  })

  it('each token is sent to its own endpoint', async () => {
    const seen: Array<[string, unknown]> = []
    stubFetch([NOT_CONFIGURED, PUBLISH_NONE], (url, body) => seen.push([url, body]))
    renderWithProviders(<CredentialsPanel />)
    await waitFor(downloadSection)

    await userEvent.type(
      within(downloadSection()).getByPlaceholderText('hf_...'),
      'hf_okumatokeni123456789',
    )
    await userEvent.click(within(downloadSection()).getByRole('button', { name: /Save token/ }))
    await userEvent.type(
      within(publishSection()).getByPlaceholderText('hf_...'),
      'hf_yazmatokeni123456789',
    )
    await userEvent.click(within(publishSection()).getByRole('button', { name: /Save token/ }))

    await waitFor(() => expect(seen).toHaveLength(2))
    expect(seen[0][0]).toMatch(/\/credentials\/hf_token$/)
    expect(seen[0][1]).toEqual({ token: 'hf_okumatokeni123456789' })
    expect(seen[1][0]).toMatch(/\/credentials\/hf_publish_token$/)
    expect(seen[1][1]).toEqual({ token: 'hf_yazmatokeni123456789' })
  })

  it('a token with the wrong permission gets a warning (write token for download, read token for publish)', async () => {
    stubFetch([
      { ...CONFIGURED, token_scope: 'write' },
      { ...PUBLISH_NONE, configured: true, source: 'managed', hint: '••••x', token_scope: 'read' },
    ])
    renderWithProviders(<CredentialsPanel />)
    await waitFor(() =>
      expect(
        within(downloadSection()).getByText(/This download token can write/),
      ).toBeInTheDocument(),
    )
    expect(within(downloadSection()).getByText('Write access')).toBeInTheDocument()
    expect(within(publishSection()).getByText(/cannot publish to the Hub/)).toBeInTheDocument()
  })

  it('the Kaggle token is entered in its own section and goes to its own endpoint', async () => {
    const seen: Array<[string, unknown]> = []
    stubFetch([NOT_CONFIGURED, PUBLISH_NONE, KAGGLE_NONE], (url, body) => seen.push([url, body]))
    renderWithProviders(<CredentialsPanel />)
    const input = await waitFor(() => within(kaggleSection()).getByPlaceholderText('KGAT_...'))
    expect(input).toHaveAttribute('type', 'password')
    expect(within(kaggleSection()).getByText(/Not configured/)).toBeInTheDocument()
    await userEvent.type(input, 'KGAT_ornektoken1234567')
    await userEvent.click(within(kaggleSection()).getByRole('button', { name: /Save token/ }))
    await waitFor(() => expect(seen).toHaveLength(1))
    expect(seen[0][0]).toMatch(/\/credentials\/kaggle_token$/)
    expect(seen[0][1]).toEqual({ token: 'KGAT_ornektoken1234567' })
  })

  it('Test: result in the UI language; warning row and account info; no token', async () => {
    const result = {
      name: 'hf_token',
      ok: true,
      checked_at: '2026-10-03T12:00:00Z',
      account: 'example-user',
      token_name: 'Akort_Read_Token',
      scope: 'read',
      checks: [
        {
          code: 'hf_authenticated',
          status: 'ok',
          detail: { account: 'example-user', token_name: 'Akort_Read_Token' },
        },
        { code: 'hf_download_read_only', status: 'ok', detail: {} },
        { code: 'hf_gated_granted', status: 'ok', detail: { repo: 'google/gemma-3-1b-it' } },
        {
          code: 'hf_gated_denied',
          status: 'warn',
          detail: { repo: 'meta-llama/Llama-3.2-1B-Instruct' },
        },
      ],
    }
    stubFetch([CONFIGURED, PUBLISH_NONE, KAGGLE_NONE], undefined, result)
    renderWithProviders(<CredentialsPanel />)
    const button = await waitFor(() =>
      within(downloadSection()).getByRole('button', { name: /^Test$/ }),
    )
    // A token that is not set has no Test button.
    expect(within(publishSection()).queryByRole('button', { name: /^Test$/ })).toBeNull()
    await userEvent.click(button)

    const status = await within(downloadSection()).findByRole('status', {
      name: 'Working, with warnings',
    })
    expect(
      within(status).getByText('Hugging Face account: example-user · token name: Akort_Read_Token'),
    ).toBeInTheDocument()
    expect(within(status).getByText('google/gemma-3-1b-it: access granted')).toBeInTheDocument()
    expect(
      within(status).getByText(/meta-llama\/Llama-3.2-1B-Instruct: no access/),
    ).toBeInTheDocument()
    expect(findRawKeys(document.body)).toEqual([])
  })

  it('Test: an invalid token is shown as a problem', async () => {
    stubFetch([CONFIGURED, PUBLISH_NONE, KAGGLE_NONE], undefined, {
      name: 'hf_token',
      ok: false,
      checked_at: '2026-10-03T12:00:00Z',
      account: null,
      token_name: null,
      scope: null,
      checks: [{ code: 'hf_invalid', status: 'fail', detail: {} }],
    })
    renderWithProviders(<CredentialsPanel />)
    await userEvent.click(
      await waitFor(() => within(downloadSection()).getByRole('button', { name: /^Test$/ })),
    )
    const status = await within(downloadSection()).findByRole('status', { name: 'Problem found' })
    expect(within(status).getByText(/The token is invalid or revoked/)).toBeInTheDocument()
  })

  it('the delete warning does not sit in the panel; it comes in the Delete token dialog and deletes once confirmed', async () => {
    const seen: Array<[string, unknown]> = []
    const publish = { ...CONFIGURED, name: 'hf_publish_token', env_var: null, token_scope: 'write' }
    stubFetch([CONFIGURED, publish, KAGGLE_NONE], (url, body) => seen.push([url, body]))
    renderWithProviders(<CredentialsPanel />)
    const remove = await waitFor(() =>
      within(publishSection()).getByRole('button', { name: /Remove token/ }),
    )
    const warning = /stored publish token will be deleted/i
    expect(screen.queryByText(warning)).toBeNull()

    await userEvent.click(remove)
    const dialog = await screen.findByRole('dialog')
    expect(within(dialog).getByText('Delete the Hugging Face publish token?')).toBeInTheDocument()
    expect(within(dialog).getByText(warning)).toBeInTheDocument()
    expect(seen).toHaveLength(0)

    await userEvent.click(within(dialog).getByRole('button', { name: /Remove token/ }))
    await waitFor(() => expect(seen).toHaveLength(1))
    expect(seen[0][0]).toMatch(/^DELETE .*\/credentials\/hf_publish_token$/)
  })

  it('cancelling the delete dialog does not delete the token', async () => {
    const seen: Array<[string, unknown]> = []
    const publish = { ...CONFIGURED, name: 'hf_publish_token', env_var: null, token_scope: 'write' }
    stubFetch([CONFIGURED, publish, KAGGLE_NONE], (url, body) => seen.push([url, body]))
    renderWithProviders(<CredentialsPanel />)
    await userEvent.click(
      await waitFor(() => within(publishSection()).getByRole('button', { name: /Remove token/ })),
    )
    const dialog = await screen.findByRole('dialog')
    await userEvent.click(within(dialog).getByRole('button', { name: i18n.t('app.cancel') }))
    expect(screen.queryByRole('dialog')).toBeNull()
    expect(seen).toHaveLength(0)
    expect(within(publishSection()).getByText('••••••••0123')).toBeInTheDocument()
  })

  it('if saving is rejected the reason is reported and the typed token stays in the field', async () => {
    useToastStore.setState({ toasts: [] })
    stubApi({
      'GET /v1/credentials': [NOT_CONFIGURED, PUBLISH_NONE, KAGGLE_NONE],
      'PUT /v1/credentials/hf_token': apiError(
        422,
        'credential_format_for_test',
        'Token hf_ ile baslamali.',
      ),
    })
    renderWithProviders(<CredentialsPanel />)
    const input = await waitFor(() => within(downloadSection()).getByPlaceholderText('hf_...'))
    await userEvent.type(input, 'yanlis-token')
    await userEvent.click(within(downloadSection()).getByRole('button', { name: /Save token/ }))
    await waitFor(() =>
      expect(useToastStore.getState().toasts.at(-1)).toMatchObject({
        tone: 'danger',
        title: 'Token hf_ ile baslamali.',
      }),
    )
    expect(input).toHaveValue('yanlis-token')
  })

  it('a non-admin user cannot edit the fields', async () => {
    useAuthStore.setState({
      user: {
        id: 'u2',
        email: 'arastirmaci@example.com',
        display_name: 'Arastirmaci',
        is_active: true,
        last_login_at: null,
        roles: ['researcher'],
      },
    })
    stubFetch([CONFIGURED, PUBLISH_NONE, KAGGLE_NONE])
    renderWithProviders(<CredentialsPanel />)
    await waitFor(() =>
      expect(within(downloadSection()).getByPlaceholderText('hf_...')).toBeDisabled(),
    )
    expect(within(publishSection()).getByPlaceholderText('hf_...')).toBeDisabled()
    expect(within(kaggleSection()).getByPlaceholderText('KGAT_...')).toBeDisabled()
    // Testing is an admin job too.
    expect(screen.queryByRole('button', { name: /^Test$/ })).toBeNull()
    expect(screen.getAllByText(/Manage credentials/).length).toBe(3)
  })
})
