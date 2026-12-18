import { screen, waitFor, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { afterEach, describe, expect, it, vi } from 'vitest'
import i18n from '@/i18n'
import { stubApi } from '@/components/domain/lifecycle.testing'
import { renderWithProviders } from '@/test/utils'
import type { ExportJobDetail } from '@/lib/types'
import { PublishGgufDialog } from './PublishGgufDialog'

const t = (key: string, options?: Record<string, unknown>) => i18n.t(key, options)
const escape = (text: string) => text.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')

const SOURCE = {
  id: 'gguf-1',
  project_id: 'p-1',
  model_version_id: null,
  base_model_id: 'bilge',
  target: 'gguf',
  status: 'completed',
  config_json: { file_prefix: 'Akort-Bilge-9B-base' },
} as unknown as ExportJobDetail

describe('Publishing a GGUF series to the Hub', () => {
  afterEach(() => vi.unstubAllGlobals())

  it('opens with the draft card; for a public publish the gate is chosen and the correct request is sent', async () => {
    const { calls } = stubApi({
      'GET /v1/exports/gguf-1/hub-card-draft': (call: { query: URLSearchParams }) => ({
        markdown: `# card for ${call.query.get('repo_id') ?? '<namespace>'}`,
      }),
      'POST /v1/exports': { id: 'pub-1', status: 'queued' },
    })
    const close = vi.fn()
    renderWithProviders(<PublishGgufDialog open onClose={close} source={SOURCE} />)

    const card = await screen.findByDisplayValue('# card for <namespace>')
    const submit = screen.getByRole('button', { name: t('exports.publish.submit') })
    expect(submit).toBeDisabled()

    await userEvent.type(
      screen.getByPlaceholderText('username/Akort-Bilge-9B-base-GGUF'),
      'example-user/Akort-Bilge-9B-base-GGUF',
    )
    await userEvent.click(screen.getByRole('button', { name: t('exports.publishGguf.redraft') }))
    await waitFor(() =>
      expect(card).toHaveValue('# card for example-user/Akort-Bilge-9B-base-GGUF'),
    )

    await userEvent.click(screen.getByRole('radio', { name: t('exports.publish.public') }))
    await userEvent.click(
      screen.getByRole('switch', { name: new RegExp(escape(t('exports.publishGguf.gated'))) }),
    )
    const publicSubmit = screen.getByRole('button', { name: t('exports.publish.submitPublic') })
    await waitFor(() => expect(publicSubmit).toBeEnabled())
    await userEvent.click(publicSubmit)
    const confirm = await screen.findByRole('dialog', { name: t('exports.publish.submitPublic') })
    await userEvent.click(
      within(confirm).getByRole('button', { name: t('exports.publish.submitPublic') }),
    )

    await waitFor(() => expect(close).toHaveBeenCalled())
    const post = calls.find((call) => call.method === 'POST' && call.path === '/v1/exports')
    expect(post?.body).toEqual({
      base_model_id: 'bilge',
      project_id: 'p-1',
      target: 'huggingface-hub',
      config: {
        repo_id: 'example-user/Akort-Bilge-9B-base-GGUF',
        source_export_id: 'gguf-1',
        private: false,
        gated: true,
        append: false,
        model_card: '# card for example-user/Akort-Bilge-9B-base-GGUF',
      },
    })
  })

  it('a part of a series is added to the repository; its card lists what is already there', async () => {
    const { calls } = stubApi({
      'GET /v1/exports/gguf-1/hub-card-draft': (call: { query: URLSearchParams }) => ({
        markdown: `# card${call.query.get('append') === 'true' ? ' with the earlier parts' : ''}`,
      }),
      'POST /v1/exports': { id: 'pub-2', status: 'queued' },
    })
    const close = vi.fn()
    renderWithProviders(<PublishGgufDialog open onClose={close} source={SOURCE} />)
    const card = await screen.findByDisplayValue('# card')

    await userEvent.type(
      screen.getByPlaceholderText('username/Akort-Bilge-9B-base-GGUF'),
      'example-user/Akort-Bilge-9B-base-GGUF',
    )
    await userEvent.click(
      screen.getByRole('switch', { name: new RegExp(escape(t('exports.publishGguf.append'))) }),
    )
    await userEvent.click(screen.getByRole('button', { name: t('exports.publishGguf.redraft') }))
    await waitFor(() => expect(card).toHaveValue('# card with the earlier parts'))
    const draft = calls.filter((call) => call.path === '/v1/exports/gguf-1/hub-card-draft').at(-1)
    expect(draft?.query.get('repo_id')).toBe('example-user/Akort-Bilge-9B-base-GGUF')

    await userEvent.click(screen.getByRole('button', { name: t('exports.publish.submit') }))
    const confirm = await screen.findByRole('dialog', { name: t('exports.publish.submit') })
    await userEvent.click(
      within(confirm).getByRole('button', { name: t('exports.publish.submit') }),
    )
    await waitFor(() => expect(close).toHaveBeenCalled())
    const post = calls.find((call) => call.method === 'POST' && call.path === '/v1/exports')
    expect(post?.body).toMatchObject({
      config: { private: true, gated: false, append: true },
    })
  })
})
