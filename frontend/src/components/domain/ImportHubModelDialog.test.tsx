import { screen, waitFor } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { beforeEach, expect, it, vi } from 'vitest'
import { ImportHubModelDialog } from './ImportHubModelDialog'
import { apiError, stubApi, type RecordedCall } from './lifecycle.testing'
import { useToastStore } from '@/components/ui/feedback'
import i18n from '@/i18n'
import { renderWithProviders } from '@/test/utils'

/**
 * Adding a model to the catalogue affects all projects and sets the input of
 * the VRAM estimate. These tests pin two guarantees of the form: the inspect
 * step cannot be skipped, and missing architecture fields are reported BEFORE adding.
 */

const PREVIEW = {
  key: 'qwen2.5-1.5b-instruct',
  display_name: 'Qwen2.5-1.5B-Instruct',
  hf_id: 'Qwen/Qwen2.5-1.5B-Instruct',
  family: 'qwen2',
  modality: 'text',
  task_types: ['llm-sft'],
  param_count: 1_543_714_304,
  context_length: 32768,
  hidden_size: 1536,
  num_layers: 28,
  num_attention_heads: 12,
  num_key_value_heads: 2,
  vocab_size: 151936,
  license: 'apache-2.0',
  license_url: 'https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct',
  requires_hf_token: false,
  supported_quantizations: ['4bit-nf4', '8bit', 'none'],
  hub: {},
  already_exists: false,
  missing_for_vram: [],
}

function stub(preview: unknown, onCreate?: (body: unknown) => void) {
  vi.stubGlobal(
    'fetch',
    vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = typeof input === 'string' ? input : input.toString()
      if (init?.method === 'POST' && url.includes('/base-models/inspect')) {
        return new Response(JSON.stringify(preview), {
          status: 200,
          headers: { 'content-type': 'application/json' },
        })
      }
      if (init?.method === 'POST' && url.includes('/base-models')) {
        onCreate?.(JSON.parse(String(init.body)))
        return new Response(JSON.stringify({ id: 'm1' }), {
          status: 201,
          headers: { 'content-type': 'application/json' },
        })
      }
      return new Response(JSON.stringify({ items: [], total: 0 }), {
        status: 200,
        headers: { 'content-type': 'application/json' },
      })
    }),
  )
}

beforeEach(() => vi.unstubAllGlobals())

it('cannot be added to the catalog without an inspection', async () => {
  stub(PREVIEW)
  renderWithProviders(<ImportHubModelDialog open onClose={() => {}} />)

  const add = screen.getByRole('button', { name: /kataloga ekle|add to catalog/i })
  expect(add).toBeDisabled()
})

it('shows the inspection result and sends the repo id on confirm', async () => {
  const sent: unknown[] = []
  stub(PREVIEW, (body) => sent.push(body))
  const user = userEvent.setup()
  renderWithProviders(<ImportHubModelDialog open onClose={() => {}} />)

  await user.type(screen.getByRole('textbox'), 'Qwen/Qwen2.5-1.5B-Instruct')
  await user.click(screen.getByRole('button', { name: /incele|inspect/i }))

  // The architecture fields are shown to the user: they are the input of the VRAM estimate.
  await waitFor(() => expect(screen.getByText('Qwen2.5-1.5B-Instruct')).toBeInTheDocument())
  expect(screen.getByText('qwen2')).toBeInTheDocument()
  expect(screen.getByText('12 / 2')).toBeInTheDocument()

  await user.click(screen.getByRole('button', { name: /kataloga ekle|add to catalog/i }))
  await waitFor(() => expect(sent).toHaveLength(1))
  expect(sent[0]).toMatchObject({ repo_id: 'Qwen/Qwen2.5-1.5B-Instruct' })
})

it('warns BEFORE ADDING when fields for VRAM are missing', async () => {
  stub({ ...PREVIEW, hidden_size: null, missing_for_vram: ['hidden_size'] })
  const user = userEvent.setup()
  renderWithProviders(<ImportHubModelDialog open onClose={() => {}} />)

  await user.type(screen.getByRole('textbox'), 'x/y')
  await user.click(screen.getByRole('button', { name: /incele|inspect/i }))

  await waitFor(() => expect(screen.getByText(/hidden_size/)).toBeInTheDocument())
})

it('shows a token warning for a gated repo', async () => {
  stub({ ...PREVIEW, requires_hf_token: true })
  const user = userEvent.setup()
  renderWithProviders(<ImportHubModelDialog open onClose={() => {}} />)

  await user.type(screen.getByRole('textbox'), 'google/gemma-2-2b-it')
  await user.click(screen.getByRole('button', { name: /incele|inspect/i }))

  await waitFor(() =>
    expect(screen.getByText(/kimlik bilgileri|Settings > Credentials/i)).toBeInTheDocument(),
  )
})

it("if inspection or adding is rejected the server's message is shown; on success the dialog closes", async () => {
  const sent: unknown[] = []
  let importRefused = true
  stubApi({
    'POST /v1/base-models/inspect': ({ body }: RecordedCall) =>
      (body as { repo_id: string }).repo_id === 'yok/boyle-repo'
        ? apiError(404, 'hub_repo_missing', 'Hugging Face uzerinde bu repo yok.')
        : { ...PREVIEW, already_exists: true },
    'POST /v1/base-models': ({ body }: RecordedCall) => {
      sent.push(body)
      return importRefused
        ? apiError(409, 'catalog_locked', 'Katalog su an guncelleniyor.')
        : { id: 'm1' }
    },
  })
  useToastStore.setState({ toasts: [] })
  const onClose = vi.fn()
  const user = userEvent.setup()
  renderWithProviders(<ImportHubModelDialog open onClose={onClose} />)

  // Inspect with Enter: without a repo the reason is given and there is nothing to add.
  await user.type(screen.getByRole('textbox'), 'yok/boyle-repo{Enter}')
  expect(await screen.findByText('Hugging Face uzerinde bu repo yok.')).toBeInTheDocument()
  expect(
    screen.getByRole('button', { name: i18n.t('hardware.import.addToCatalog') }),
  ).toBeDisabled()

  // A model already in the catalogue: the button says "refresh fields" and asks to overwrite.
  await user.clear(screen.getByRole('textbox'))
  await user.type(screen.getByRole('textbox'), 'Qwen/Qwen2.5-1.5B-Instruct')
  await user.click(screen.getByRole('button', { name: i18n.t('hardware.import.inspect') }))
  expect(await screen.findByText(i18n.t('hardware.import.alreadyExists'))).toBeInTheDocument()
  expect(screen.queryByText('Hugging Face uzerinde bu repo yok.')).toBeNull()
  await user.click(screen.getByRole('button', { name: i18n.t('hardware.import.refresh') }))
  expect(await screen.findByText('Katalog su an guncelleniyor.')).toBeInTheDocument()
  expect(sent[0]).toEqual({ repo_id: 'Qwen/Qwen2.5-1.5B-Instruct', overwrite: true })
  expect(onClose).not.toHaveBeenCalled()

  // The second attempt succeeds: notification, the dialog closes, the fields are cleared.
  importRefused = false
  await user.click(screen.getByRole('button', { name: i18n.t('hardware.import.refresh') }))
  await waitFor(() => expect(onClose).toHaveBeenCalledTimes(1))
  expect(useToastStore.getState().toasts.at(-1)).toMatchObject({
    tone: 'ok',
    title: i18n.t('hardware.import.done', { name: 'Qwen2.5-1.5B-Instruct' }),
  })
  expect(screen.getByRole('textbox')).toHaveValue('')
})

it('the cancel button closes the dialog and clears the input', async () => {
  stub(PREVIEW)
  const onClose = vi.fn()
  renderWithProviders(<ImportHubModelDialog open onClose={onClose} />)
  await userEvent.type(screen.getByRole('textbox'), 'x/y')
  await userEvent.click(screen.getByRole('button', { name: i18n.t('app.cancel') }))
  expect(onClose).toHaveBeenCalledTimes(1)
  expect(screen.getByRole('textbox')).toHaveValue('')
})
