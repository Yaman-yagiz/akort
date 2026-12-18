import { screen, waitFor, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { beforeEach, describe, expect, it, vi } from 'vitest'
import { apiError, stubApi } from './lifecycle.testing'
import { PublishToHubDialog } from './PublishToHubDialog'
import { useToastStore } from '@/components/ui/feedback'
import i18n from '@/i18n'
import { renderWithProviders } from '@/test/utils'

/**
 * Publishing cannot be undone. These tests pin that the form cannot drag the
 * user into a public publish by accident and that it shows the blockers
 * BEFOREHAND.
 */

const READY = { can_publish: true, blockers: [], available_sources: ['adapter'] }

const NO_TOKEN = {
  can_publish: false,
  blockers: [
    {
      code: 'hf_publish_token_missing',
      severity: 'error',
      message: 'Hugging Face token is not configured.',
      detail: {},
    },
  ],
  available_sources: ['adapter'],
}

function stub(readiness: unknown, onPost?: (body: unknown) => void) {
  vi.stubGlobal(
    'fetch',
    vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = typeof input === 'string' ? input : input.toString()
      if (init?.method === 'POST' && url.includes('/exports')) {
        onPost?.(JSON.parse(String(init.body)))
        return new Response(JSON.stringify({ id: 'e1' }), {
          status: 201,
          headers: { 'content-type': 'application/json' },
        })
      }
      const body = url.includes('publish-readiness') ? readiness : { items: [], total: 0 }
      return new Response(JSON.stringify(body), {
        status: 200,
        headers: { 'content-type': 'application/json' },
      })
    }),
  )
}

function open(readiness: unknown, onPost?: (body: unknown) => void) {
  stub(readiness, onPost)
  renderWithProviders(<PublishToHubDialog open onClose={() => {}} versionId={'v1' as never} />)
}

describe('PublishToHubDialog', () => {
  beforeEach(() => vi.unstubAllGlobals())

  it('a PRIVATE repo is selected by default', async () => {
    open(READY)
    await waitFor(() =>
      expect(screen.getByRole('radio', { name: /Private/ })).toHaveAttribute(
        'aria-checked',
        'true',
      ),
    )
    expect(screen.getByRole('button', { name: /Publish privately/ })).toBeInTheDocument()
  })

  it('shows a clear warning when public is selected', async () => {
    open(READY)
    await userEvent.click(screen.getByRole('radio', { name: /Public/ }))
    expect(screen.getByText(/cannot be undone/i)).toBeInTheDocument()
    expect(screen.getByText(/does not recall copies/i)).toBeInTheDocument()
    expect(screen.getByRole('button', { name: /Publish publicly/ })).toBeInTheDocument()
  })

  it('without a token shows the blocker up front and disables sending', async () => {
    open(NO_TOKEN)
    // The blocker text is not the server's sentence but the code's equivalent in the UI language.
    await waitFor(() =>
      expect(screen.getByText(/No Hugging Face publish token is configured/)).toBeInTheDocument(),
    )
    await userEvent.type(screen.getByPlaceholderText('org/model-name'), 'a/b')
    expect(screen.getByRole('button', { name: /Publish privately/ })).toBeDisabled()
  })

  it('cannot be sent with an invalid repo id', async () => {
    open(READY)
    await waitFor(() => expect(screen.getByPlaceholderText('org/model-name')).toBeInTheDocument())
    await userEvent.type(screen.getByPlaceholderText('org/model-name'), 'sadece-depo')
    expect(screen.getByRole('button', { name: /Publish privately/ })).toBeDisabled()
    expect(screen.getByText(/username\/model-name/)).toBeInTheDocument()
  })

  it('sends the correct body with a valid repo id', async () => {
    const posted: unknown[] = []
    open(READY, (body) => posted.push(body))
    await waitFor(() => expect(screen.getByPlaceholderText('org/model-name')).toBeInTheDocument())
    await userEvent.type(screen.getByPlaceholderText('org/model-name'), 'yaman/soc')
    await userEvent.click(screen.getByRole('button', { name: /Publish privately/ }))

    // Publishing is the only action that leaves the network and cannot be undone; the
    // first click only opens the confirmation modal, the request is NOT sent YET.
    expect(posted).toHaveLength(0)
    const dialogs = screen.getAllByRole('dialog')
    await userEvent.click(
      within(dialogs[dialogs.length - 1]).getByRole('button', { name: /Publish privately/ }),
    )

    await waitFor(() => expect(posted).toHaveLength(1))
    expect(posted[0]).toMatchObject({
      target: 'huggingface-hub',
      config: { repo_id: 'yaman/soc', source: 'adapter', private: true },
    })
  })

  it('the publish request is NOT sent without confirmation', async () => {
    const posted: unknown[] = []
    open(READY, (body) => posted.push(body))
    await waitFor(() => expect(screen.getByPlaceholderText('org/model-name')).toBeInTheDocument())
    await userEvent.type(screen.getByPlaceholderText('org/model-name'), 'yaman/soc')
    await userEvent.click(screen.getByRole('button', { name: /Publish privately/ }))

    const dialogs = screen.getAllByRole('dialog')
    await userEvent.click(
      within(dialogs[dialogs.length - 1]).getByRole('button', { name: /Cancel/ }),
    )

    expect(posted).toHaveLength(0)
  })

  it('public GGUF publish: warning, source, commit message and PR choice go into the body', async () => {
    useToastStore.setState({ toasts: [] })
    const { calls } = stubApi({
      '/v1/exports/publish-readiness/v1': {
        can_publish: true,
        blockers: [
          { code: 'base_license_unknown', severity: 'warning', message: 'lisans?', detail: {} },
        ],
        available_sources: ['adapter', 'gguf'],
      },
      'POST /v1/exports': { id: 'e1' },
    })
    const onClose = vi.fn()
    renderWithProviders(
      <PublishToHubDialog open onClose={onClose} versionId={'v1' as never} defaultRepoName="soc" />,
    )
    // A warning does not block sending but is shown first.
    expect(await screen.findByText(i18n.t('hubBlocker.base_license_unknown'))).toBeInTheDocument()
    const repo = screen.getByPlaceholderText('org/model-name')
    // The default name only fills the repo part; the owner is typed by hand.
    expect(repo).toHaveValue('/soc')
    await userEvent.clear(repo)
    await userEvent.type(repo, 'kurum/soc-gguf')
    await userEvent.click(screen.getByRole('button', { name: /What to upload/ }))
    await userEvent.click(await screen.findByRole('option', { name: 'GGUF files' }))
    await userEvent.click(screen.getByRole('radio', { name: /Public/ }))
    await userEvent.type(screen.getByPlaceholderText('Upload from Akort'), '  ilk surum  ')
    const pr = screen.getByRole('switch', { name: /Open a pull request/ })
    await userEvent.click(pr)
    expect(pr).toHaveAttribute('aria-checked', 'true')

    await userEvent.click(screen.getByRole('button', { name: 'Publish publicly' }))
    const confirm = screen.getAllByRole('dialog').at(-1)!
    expect(confirm).toHaveTextContent('Will upload PUBLICLY to kurum/soc-gguf.')
    await userEvent.click(within(confirm).getByRole('button', { name: 'Publish publicly' }))

    await waitFor(() => expect(onClose).toHaveBeenCalledTimes(1))
    expect(calls.find((call) => call.method === 'POST')?.body).toEqual({
      model_version_id: 'v1',
      target: 'huggingface-hub',
      config: {
        repo_id: 'kurum/soc-gguf',
        source: 'gguf',
        private: false,
        create_pr: true,
        commit_message: 'ilk surum',
      },
    })
    expect(useToastStore.getState().toasts.at(-1)).toMatchObject({
      tone: 'ok',
      title: i18n.t('exports.publish.queued'),
    })
  })

  it('two-person rule: the publish turns into an approval request', async () => {
    useToastStore.setState({ toasts: [] })
    const { calls } = stubApi({
      '/v1/exports/publish-readiness/v1': READY,
      'POST /v1/approval-requests': { id: 'ar-1', status: 'pending' },
    })
    const onClose = vi.fn()
    renderWithProviders(
      <PublishToHubDialog open onClose={onClose} versionId={'v1' as never} twoPerson />,
    )
    expect(
      await screen.findByText(i18n.t('enterprise.approvals.ruleHintPublish')),
    ).toBeInTheDocument()
    await userEvent.type(screen.getByPlaceholderText('org/model-name'), 'kurum/soc')
    await userEvent.click(
      screen.getByRole('button', { name: i18n.t('enterprise.approvals.request') }),
    )
    const confirm = screen.getAllByRole('dialog').at(-1)!
    await userEvent.click(within(confirm).getByRole('button', { name: /Publish privately/ }))
    await waitFor(() => expect(onClose).toHaveBeenCalledTimes(1))
    expect(calls.some((call) => call.path === '/v1/exports')).toBe(false)
    expect(calls.find((call) => call.path === '/v1/approval-requests')?.body).toEqual({
      action: 'model_version.publish',
      model_version_id: 'v1',
      config: { repo_id: 'kurum/soc', source: 'adapter', private: true, create_pr: false },
    })
    expect(useToastStore.getState().toasts.at(-1)).toMatchObject({
      tone: 'ok',
      title: i18n.t('enterprise.approvals.requested'),
      description: i18n.t('enterprise.approvals.requestedHint'),
    })
  })

  it('if the server reports the two-person rule it says an approval must be requested; other rejections as is', async () => {
    let code = 'two_person_rule'
    stubApi({
      '/v1/exports/publish-readiness/v1': READY,
      'POST /v1/exports': () =>
        apiError(409, code, code === 'two_person_rule' ? 'Onay gerekli.' : 'Depo adi alinmis.'),
    })
    const onClose = vi.fn()
    renderWithProviders(<PublishToHubDialog open onClose={onClose} versionId={'v1' as never} />)
    const repo = await screen.findByPlaceholderText('org/model-name')
    await userEvent.type(repo, 'kurum/soc')
    const publish = async () => {
      await userEvent.click(screen.getByRole('button', { name: /Publish privately/ }))
      const confirm = screen.getAllByRole('dialog').at(-1)!
      await userEvent.click(within(confirm).getByRole('button', { name: /Publish privately/ }))
    }
    await publish()
    expect(await screen.findByText(i18n.t('enterprise.approvals.ruleActive'))).toBeInTheDocument()
    code = 'hub_repo_taken'
    await publish()
    expect(await screen.findByText('Depo adi alinmis.')).toBeInTheDocument()
    expect(onClose).not.toHaveBeenCalled()
  })

  it('cancel closes the dialog', async () => {
    stub(READY)
    const onClose = vi.fn()
    renderWithProviders(<PublishToHubDialog open onClose={onClose} versionId={'v1' as never} />)
    await userEvent.click(await screen.findByRole('button', { name: 'Cancel' }))
    expect(onClose).toHaveBeenCalledTimes(1)
  })

  it('only ready sources are listed', async () => {
    stub({ ...READY, available_sources: ['adapter', 'gguf'] })
    renderWithProviders(<PublishToHubDialog open onClose={() => {}} versionId={'v1' as never} />)
    await waitFor(() => expect(screen.getByText(/What to upload/)).toBeInTheDocument())
    await userEvent.click(screen.getByRole('button', { name: /What to upload/ }))
    const options = screen.getAllByRole('option')
    expect(options).toHaveLength(2)
    expect(screen.queryByRole('option', { name: /Merged full model/ })).toBeNull()
  })
})
