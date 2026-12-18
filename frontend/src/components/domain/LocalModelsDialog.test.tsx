import { screen, waitFor, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { useState } from 'react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { useToastStore } from '@/components/ui/feedback'
import i18n from '@/i18n'
import { formatBytes } from '@/lib/format'
import { findRawKeys } from '@/test/rawKeys'
import { renderWithProviders } from '@/test/utils'
import { useAuthStore } from '@/store/auth'
import { apiError, page, stubApi } from './lifecycle.testing'
import { LocalModelsDialog } from './LocalModelsDialog'

const t = (key: string, options?: Record<string, unknown>) => i18n.t(key, options)

const GGUF_PATH = '/srv/models/xiyan/model-Q4_K_M.gguf'

const LISTING = {
  enabled: true,
  roots: [{ source: 'local', path: '/srv/models', writable: true }],
  candidates: [
    {
      path: GGUF_PATH,
      format: 'gguf',
      source: 'local',
      name: 'model-Q4_K_M',
      size_bytes: 1_929_899_712,
      file_count: 1,
      imported_base_model_id: null,
    },
  ],
  uploads_enabled: true,
  truncated: false,
}

const PREVIEW = {
  key: 'local-merged-q4_k_m-1234abcd',
  display_name: 'Merged (Q4_K_M)',
  local_path: GGUF_PATH,
  source: 'local',
  weights_format: 'gguf',
  weights_bytes: 1_929_899_712,
  weights_quantization: 'Q4_K_M',
  family: 'qwen2',
  modality: 'text',
  task_types: ['inference'],
  param_count: 3_085_938_688,
  param_count_estimated: false,
  context_length: 32768,
  hidden_size: 2048,
  num_layers: 36,
  num_attention_heads: 16,
  num_key_value_heads: 2,
  vocab_size: 151936,
  license: null,
  license_url: null,
  has_chat_template: false,
  missing_for_vram: [],
  warnings: ['no_chat_template'],
  gguf: { quantization: 'Q4_K_M' },
  already_exists: false,
}

function local(id: string, source: string, name: string) {
  return {
    id,
    key: id,
    display_name: name,
    hf_id: null,
    local_path: `/srv/models/uploads/${id}/m.gguf`,
    family: 'qwen2',
    modality: 'text',
    task_types: ['inference'],
    param_count: 3_085_938_688,
    context_length: 32768,
    license: null,
    requires_hf_token: false,
    supported_quantizations: ['none'],
    is_verified_on_this_gpu: false,
    notes: null,
    source,
    weights_format: 'gguf',
    weights_bytes: 1_929_899_712,
    weights_quantization: 'Q4_K_M',
  }
}

function mount() {
  return renderWithProviders(<LocalModelsDialog open onClose={() => {}} />)
}

describe('Local models dialog', () => {
  beforeEach(() => {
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
  })
  afterEach(() => vi.unstubAllGlobals())

  it('states the setup step when no directory is configured', async () => {
    stubApi({
      '/v1/base-models/local': { ...LISTING, enabled: false, roots: [], candidates: [] },
    })
    mount()
    expect(await screen.findByText(t('localModels.disabledTitle'))).toBeInTheDocument()
    expect(screen.getByText(/LOCAL_MODELS_DIR/)).toBeInTheDocument()
  })

  it('a GGUF on the server is inspected, shown with its warnings and added to the catalog', async () => {
    const { calls } = stubApi({
      '/v1/base-models/local': LISTING,
      'POST /v1/base-models/local/inspect': PREVIEW,
      'POST /v1/base-models/local': { id: 'bm-new', ...PREVIEW },
      '/v1/base-models': page([local('bm-new', 'local', 'XiYan')]),
    })
    mount()
    const row = (await screen.findByText('model-Q4_K_M')).closest('li') as HTMLElement
    expect(within(row).getByText('GGUF')).toBeInTheDocument()
    await userEvent.click(within(row).getByRole('button', { name: t('localModels.inspect') }))

    const preview = await screen.findByTestId('local-model-preview')
    expect(preview).toHaveTextContent('Merged (Q4_K_M)')
    expect(screen.getByText(t('localModels.ggufOnlyInference'))).toBeInTheDocument()
    expect(screen.getByText(t('localModels.warnings.no_chat_template'))).toBeInTheDocument()
    expect(findRawKeys(document.body)).toEqual([])

    const name = screen.getByRole('textbox', { name: t('localModels.displayName') })
    await userEvent.clear(name)
    await userEvent.type(name, 'XiYan SQL')
    await userEvent.click(screen.getByRole('button', { name: t('localModels.addToCatalog') }))
    await waitFor(() =>
      expect(calls.some((c) => c.method === 'POST' && c.path === '/v1/base-models/local')).toBe(
        true,
      ),
    )
    const created = calls.find((c) => c.method === 'POST' && c.path === '/v1/base-models/local')
    expect(created?.body).toEqual({ path: GGUF_PATH, display_name: 'XiYan SQL', overwrite: false })
    // Switch to the added tab.
    expect(await screen.findByText('XiYan')).toBeInTheDocument()
  })

  it('removes an uploaded model with its files; no file option for one in the server directory', async () => {
    const { calls } = stubApi({
      '/v1/base-models/local': LISTING,
      '/v1/base-models': page([
        local('bm-up', 'upload', 'Yuklenen'),
        local('bm-dir', 'local', 'Dizindeki'),
        { ...local('bm-hub', 'hf', 'Hub modeli'), source: 'hf' },
      ]),
      'DELETE /v1/base-models/bm-up': { deleted: true, disabled: false, files_deleted: true },
    })
    mount()
    await userEvent.click(screen.getByRole('radio', { name: t('localModels.tabs.added') }))
    expect(await screen.findByText('Yuklenen')).toBeInTheDocument()
    expect(screen.queryByText('Hub modeli')).toBeNull()

    const dirRow = screen.getByText('Dizindeki').closest('li') as HTMLElement
    await userEvent.click(
      within(dirRow).getByRole('button', {
        name: t('localModels.added.removeNamed', { name: 'Dizindeki' }),
      }),
    )
    expect(within(dirRow).queryByText(t('localModels.added.deleteFiles'))).toBeNull()

    const uploadRow = screen.getByText('Yuklenen').closest('li') as HTMLElement
    await userEvent.click(
      within(uploadRow).getByRole('button', {
        name: t('localModels.added.removeNamed', { name: 'Yuklenen' }),
      }),
    )
    await userEvent.click(within(uploadRow).getByText(t('localModels.added.deleteFiles')))
    const confirm = within(uploadRow).getByRole('button', { name: t('localModels.added.confirm') })
    // It cannot be removed without typing the name.
    expect(confirm).toBeDisabled()
    await userEvent.type(within(uploadRow).getByRole('textbox'), 'Yuklenen')
    await userEvent.click(confirm)
    await waitFor(() =>
      expect(calls.some((c) => c.method === 'DELETE' && c.path === '/v1/base-models/bm-up')).toBe(
        true,
      ),
    )
    const removed = calls.find((c) => c.method === 'DELETE')
    expect(removed?.query.get('delete_files')).toBe('true')
    expect(removed?.body).toEqual({ confirm_name: 'Yuklenen' })
  })

  it('the upload tab summarizes the selection and states the files that will be skipped', async () => {
    stubApi({ '/v1/base-models/local': LISTING })
    mount()
    await userEvent.click(screen.getByRole('radio', { name: t('localModels.tabs.upload') }))
    const folder = screen.getByTestId('local-upload-folder') as HTMLInputElement
    const files = [
      Object.defineProperty(new File(['{}'], 'config.json'), 'webkitRelativePath', {
        value: 'qwen/config.json',
      }),
      Object.defineProperty(
        new File([new Uint8Array(8)], 'model.safetensors'),
        'webkitRelativePath',
        {
          value: 'qwen/model.safetensors',
        },
      ),
      Object.defineProperty(new File(['x'], 'train.py'), 'webkitRelativePath', {
        value: 'qwen/train.py',
      }),
    ]
    await userEvent.upload(folder, files)
    expect(await screen.findByTestId('local-upload-summary')).toHaveTextContent('Hugging Face')
    expect(screen.getByText(/train\.py/)).toBeInTheDocument()
    expect(screen.getByRole('textbox', { name: t('localModels.upload.name') })).toHaveValue('qwen')
  })
})

/** Raw byte PUT: `stubApi` assumes a JSON body, so fetch is mocked by hand. */
interface UploadCall {
  method: string
  path: string
  query: URLSearchParams
  body: unknown
}

const UPLOADED_PATH = '/srv/models/uploads/up-1/xiyan-Q4_K_M.gguf'

function uploadServer(
  options: {
    onPut?: (offset: number, init: RequestInit) => Promise<void> | void
    refuseStart?: boolean
    deleteFails?: boolean
  } = {},
): UploadCall[] {
  const calls: UploadCall[] = []
  const json = (status: number, payload: unknown) =>
    new Response(JSON.stringify(payload), {
      status,
      headers: { 'content-type': 'application/json' },
    })
  vi.stubGlobal(
    'fetch',
    vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = new URL(String(input), 'http://test')
      const path = url.pathname.replace(/^\/api/, '')
      const method = (init?.method ?? 'GET').toUpperCase()
      const raw = init?.body
      const body =
        raw instanceof Blob ? { bytes: raw.size } : raw ? JSON.parse(String(raw)) : undefined
      calls.push({ method, path, query: url.searchParams, body })
      if (method === 'GET' && path === '/v1/base-models/local') return json(200, LISTING)
      if (method === 'POST' && path === '/v1/base-models/local/uploads') {
        if (options.refuseStart) {
          return json(507, {
            code: 'local_upload_no_space',
            message: 'Model dizininde yer kalmadi.',
            detail: {},
          })
        }
        const files = (body as { files: Array<{ path: string; size_bytes: number }> }).files
        return json(201, {
          id: 'up-1',
          name: (body as { name: string }).name,
          format: 'gguf',
          files: files.map((file) => ({ ...file, received_bytes: 0 })),
          chunk_bytes: 4,
          complete: false,
        })
      }
      if (method === 'PUT') {
        const offset = Number(url.searchParams.get('offset'))
        await options.onPut?.(offset, init!)
        return json(200, { index: 0, received_bytes: offset + (raw as Blob).size })
      }
      if (method === 'POST' && path === '/v1/base-models/local/uploads/up-1/complete') {
        return json(200, { path: UPLOADED_PATH, format: 'gguf' })
      }
      if (method === 'POST' && path === '/v1/base-models/local/inspect') {
        return json(200, {
          ...PREVIEW,
          local_path: (body as { path: string }).path,
          source: 'upload',
        })
      }
      if (method === 'DELETE' && path === '/v1/base-models/local/uploads/up-1') {
        return options.deleteFails
          ? json(500, { code: 'internal_error', message: 'x', detail: {} })
          : new Response(null, { status: 204 })
      }
      return json(404, { code: 'not_found', message: 'bulunamadi', detail: {} })
    }),
  )
  return calls
}

function ggufFile(): File {
  return new File([new Uint8Array(10)], 'xiyan-Q4_K_M.gguf')
}

async function openUpload() {
  await userEvent.click(screen.getByRole('radio', { name: t('localModels.tabs.upload') }))
  // The button opens the hidden file picker; in jsdom the selection is given directly.
  await userEvent.click(
    await screen.findByRole('button', { name: t('localModels.upload.pickGguf') }),
  )
  await userEvent.upload(screen.getByTestId('local-upload-file') as HTMLInputElement, ggufFile())
}

describe('Local model upload and removal flows', () => {
  beforeEach(() => {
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
    useToastStore.setState({ toasts: [] })
  })
  afterEach(() => vi.unstubAllGlobals())

  it('a GGUF is uploaded in chunks with visible progress; when done the uploaded file is inspected', async () => {
    let release: () => void = () => {}
    const held = new Promise<void>((resolve) => {
      release = resolve
    })
    const calls = uploadServer({ onPut: (offset) => (offset === 4 ? held : undefined) })
    mount()
    await openUpload()
    expect(await screen.findByTestId('local-upload-summary')).toHaveTextContent(
      t('localModels.upload.selected', { format: 'GGUF', count: 1, size: formatBytes(10) }),
    )
    const name = screen.getByRole('textbox', { name: t('localModels.upload.name') })
    // The name comes from the file name, without the extension.
    expect(name).toHaveValue('xiyan-Q4_K_M')
    await userEvent.clear(name)
    await userEvent.type(name, 'xiyan-sql')
    await userEvent.click(screen.getByRole('button', { name: t('localModels.upload.start') }))

    // While waiting for the second chunk: progress and cancel button visible, selection locked.
    expect(
      await screen.findByText(
        t('localModels.upload.progress', { sent: formatBytes(4), total: formatBytes(10) }),
      ),
    ).toBeInTheDocument()
    expect(screen.getByRole('progressbar')).toBeInTheDocument()
    expect(screen.getByRole('button', { name: t('app.cancel') })).toBeInTheDocument()
    expect(screen.getByRole('button', { name: t('localModels.upload.pickGguf') })).toBeDisabled()
    expect(name).toBeDisabled()
    release()

    const preview = await screen.findByTestId('local-model-preview')
    expect(preview).toHaveTextContent(UPLOADED_PATH)
    expect(useToastStore.getState().toasts.at(-1)).toMatchObject({
      tone: 'ok',
      title: t('localModels.upload.uploaded'),
    })
    expect(calls.find((c) => c.path === '/v1/base-models/local/uploads')?.body).toEqual({
      name: 'xiyan-sql',
      files: [{ path: 'xiyan-Q4_K_M.gguf', size_bytes: 10 }],
    })
    expect(
      calls.filter((c) => c.method === 'PUT').map((c) => [c.query.get('offset'), c.body]),
    ).toEqual([
      ['0', { bytes: 4 }],
      ['4', { bytes: 4 }],
      ['8', { bytes: 2 }],
    ])
    expect(calls.find((c) => c.path === '/v1/base-models/local/inspect')?.body).toEqual({
      path: UPLOADED_PATH,
    })
    // The selection is cleared: the same file is not uploaded twice.
    expect(screen.queryByTestId('local-upload-summary')).toBeNull()
  })

  it('cancel: the transfer stops, the partial upload on the server is asked to be deleted, no error is shown', async () => {
    const calls = uploadServer({
      // The chunk hangs; like a real fetch it ends with AbortError on cancel.
      onPut: (_offset, init) =>
        new Promise<void>((_resolve, reject) => {
          init.signal?.addEventListener('abort', () =>
            reject(new DOMException('Aborted', 'AbortError')),
          )
        }),
      // Cancel completes even if the server cannot delete the partial upload.
      deleteFails: true,
    })
    mount()
    await openUpload()
    await userEvent.click(screen.getByRole('button', { name: t('localModels.upload.start') }))
    const cancel = await screen.findByRole('button', { name: t('app.cancel') })
    await userEvent.click(cancel)
    await waitFor(() =>
      expect(useToastStore.getState().toasts.at(-1)).toMatchObject({
        tone: 'info',
        title: t('localModels.upload.cancelled'),
      }),
    )
    expect(
      calls.some((c) => c.method === 'DELETE' && c.path === '/v1/base-models/local/uploads/up-1'),
    ).toBe(true)
    await waitFor(() =>
      expect(screen.getByRole('button', { name: t('localModels.upload.start') })).toBeEnabled(),
    )
    expect(screen.queryByRole('button', { name: t('app.cancel') })).toBeNull()
    expect(screen.queryByRole('progressbar')).toBeNull()
    expect(screen.queryByRole('alert')).toBeNull()
    expect(calls.some((c) => c.path.endsWith('/complete'))).toBe(false)
  })

  it("if the upload cannot start the server's reason shows in the dialog", async () => {
    uploadServer({ refuseStart: true })
    mount()
    await userEvent.click(screen.getByRole('radio', { name: t('localModels.tabs.upload') }))
    await userEvent.click(
      await screen.findByRole('button', { name: t('localModels.upload.pickFolder') }),
    )
    const inFolder = (name: string, size: number) =>
      Object.defineProperty(new File([new Uint8Array(size)], name), 'webkitRelativePath', {
        value: `qwen/${name}`,
      })
    await userEvent.upload(screen.getByTestId('local-upload-folder') as HTMLInputElement, [
      inFolder('config.json', 2),
      inFolder('model.safetensors', 8),
    ])
    await userEvent.click(screen.getByRole('button', { name: t('localModels.upload.start') }))
    expect(await screen.findByText('Model dizininde yer kalmadi.')).toBeInTheDocument()
    expect(screen.getByRole('button', { name: t('localModels.upload.start') })).toBeEnabled()
  })

  it('if inspection is rejected the reason is stated; after closing and reopening the dialog starts over', async () => {
    let refuse = true
    stubApi({
      '/v1/base-models/local': LISTING,
      'POST /v1/base-models/local/inspect': () =>
        refuse ? apiError(422, 'local_model_unreadable', 'GGUF basligi okunamadi.') : PREVIEW,
    })
    const onClose = vi.fn()
    function Harness() {
      const [open, setOpen] = useState(true)
      return (
        <>
          <button type="button" onClick={() => setOpen(true)}>
            yeniden ac
          </button>
          <LocalModelsDialog
            open={open}
            onClose={() => {
              onClose()
              setOpen(false)
            }}
          />
        </>
      )
    }
    renderWithProviders(<Harness />)
    const row = (await screen.findByText('model-Q4_K_M')).closest('li') as HTMLElement
    await userEvent.click(within(row).getByRole('button', { name: t('localModels.inspect') }))
    expect(await screen.findByText('GGUF basligi okunamadi.')).toBeInTheDocument()
    refuse = false
    await userEvent.click(within(row).getByRole('button', { name: t('localModels.inspect') }))
    expect(await screen.findByTestId('local-model-preview')).toBeInTheDocument()
    expect(screen.queryByText('GGUF basligi okunamadi.')).toBeNull()

    await userEvent.click(screen.getByRole('radio', { name: t('localModels.tabs.upload') }))
    await userEvent.click(screen.getByRole('button', { name: t('app.close') }))
    expect(onClose).toHaveBeenCalledTimes(1)
    expect(screen.queryByRole('dialog')).toBeNull()

    await userEvent.click(screen.getByRole('button', { name: 'yeniden ac' }))
    // Server tab, no preview.
    expect(screen.getByRole('radio', { name: t('localModels.tabs.server') })).toHaveAttribute(
      'aria-checked',
      'true',
    )
    expect(screen.queryByTestId('local-model-preview')).toBeNull()
  })

  it('cancelling the removal confirmation closes it; rejection and disabling are reported', async () => {
    let attempt = 0
    stubApi({
      '/v1/base-models/local': LISTING,
      '/v1/base-models': page([local('bm-dir', 'local', 'Dizindeki')]),
      'DELETE /v1/base-models/bm-dir': () => {
        attempt += 1
        return attempt === 1
          ? apiError(409, 'base_model_locked', 'Model calisan bir oturumda kullaniliyor.')
          : { deleted: false, disabled: true, files_deleted: false }
      },
    })
    mount()
    await userEvent.click(screen.getByRole('radio', { name: t('localModels.tabs.added') }))
    const row = (await screen.findByText('Dizindeki')).closest('li') as HTMLElement
    const openConfirm = () =>
      userEvent.click(
        within(row).getByRole('button', {
          name: t('localModels.added.removeNamed', { name: 'Dizindeki' }),
        }),
      )
    await openConfirm()
    await userEvent.type(within(row).getByRole('textbox'), 'Dizin')
    await userEvent.click(within(row).getByRole('button', { name: t('app.cancel') }))
    expect(within(row).queryByRole('textbox')).toBeNull()

    // A reopened confirmation has none of the earlier input.
    await openConfirm()
    expect(within(row).getByRole('textbox')).toHaveValue('')
    await userEvent.type(within(row).getByRole('textbox'), 'Dizindeki')
    await userEvent.click(within(row).getByRole('button', { name: t('localModels.added.confirm') }))
    await waitFor(() =>
      expect(useToastStore.getState().toasts.at(-1)).toMatchObject({
        tone: 'danger',
        title: 'Model calisan bir oturumda kullaniliyor.',
      }),
    )

    await openConfirm()
    await userEvent.type(within(row).getByRole('textbox'), 'Dizindeki')
    await userEvent.click(within(row).getByRole('button', { name: t('localModels.added.confirm') }))
    // A model in use is not deleted but disabled; the user is told so.
    await waitFor(() =>
      expect(useToastStore.getState().toasts.at(-1)).toMatchObject({
        tone: 'ok',
        title: t('localModels.added.disabled', { name: 'Dizindeki' }),
      }),
    )
  })
})
