import { screen, waitFor } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { afterEach, describe, expect, it, vi } from 'vitest'
import i18n from '@/i18n'
import { stubApi } from '@/components/domain/lifecycle.testing'
import { renderWithProviders } from '@/test/utils'
import { BaseModelGgufDialog } from './BaseModelGgufDialog'

const t = (key: string, options?: Record<string, unknown>) => i18n.t(key, options)
const escape = (text: string) => text.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')

/** The project's Select is a button + listbox: open it, click the option. */
async function choose(label: string, option: RegExp, index = 0) {
  const triggers = screen.getAllByRole('button', { name: new RegExp(escape(label)) })
  await userEvent.click(triggers[index])
  await userEvent.click(await screen.findByRole('option', { name: option }))
}

async function optionsOf(label: string): Promise<string[]> {
  await userEvent.click(screen.getByRole('button', { name: new RegExp(escape(label)) }))
  const names = screen.getAllByRole('option').map((option) => option.textContent ?? '')
  await userEvent.keyboard('{Escape}')
  return names
}

const MODELS = {
  items: [
    {
      id: 'bilge',
      display_name: 'Bilge-9B-base',
      hf_id: 'BILGEM-AI/Bilge-9B-base',
      param_count: 9_030_000_000,
      license: 'other',
      weights_format: 'hf',
    },
    {
      id: 'local-gguf',
      display_name: 'Already GGUF',
      hf_id: null,
      param_count: 1_000_000_000,
      license: null,
      weights_format: 'gguf',
    },
  ],
  total: 2,
  limit: 200,
  offset: 0,
}

const DATASETS = { items: [{ id: 'ds', name: 'turkce-vikipedi' }], total: 1, limit: 100, offset: 0 }
const VERSIONS = [
  { id: 'v-ready', version_no: 2, status: 'ready' },
  { id: 'v-old', version_no: 1, status: 'invalid' },
]

function routes() {
  return stubApi({
    'GET /v1/base-models': MODELS,
    'GET /v1/datasets': DATASETS,
    'GET /v1/datasets/ds/versions': VERSIONS,
    'POST /v1/exports': { id: 'job-1', status: 'queued', target: 'gguf' },
  })
}

describe('GGUF from base model dialog', () => {
  afterEach(() => vi.unstubAllGlobals())

  it('lists only models with HF weights and warns when there is no project', async () => {
    routes()
    renderWithProviders(
      <BaseModelGgufDialog open onClose={() => {}} projectId={null} onCreated={() => {}} />,
    )
    expect(await screen.findByText(t('exports.baseGguf.noProject'))).toBeInTheDocument()
    await waitFor(async () =>
      expect((await optionsOf(t('exports.baseGguf.model'))).join(' ')).toMatch(/Bilge-9B-base/),
    )
    expect((await optionsOf(t('exports.baseGguf.model'))).join(' ')).not.toMatch(/Already GGUF/)
  })

  it('IQ2 types cannot start without imatrix; once enabled the correct request is sent', async () => {
    const { calls } = routes()
    const created = vi.fn()
    renderWithProviders(
      <BaseModelGgufDialog open onClose={() => {}} projectId="p-1" onCreated={created} />,
    )
    await waitFor(async () =>
      expect((await optionsOf(t('exports.baseGguf.model'))).join(' ')).toMatch(/Bilge-9B-base/),
    )
    await choose(t('exports.baseGguf.model'), /Bilge-9B-base/)
    await userEvent.click(screen.getByRole('button', { name: t('exports.baseGguf.presets.full') }))

    // IQ2_S in the full series needs an imatrix (IQ2_M does not; same list as llama-quantize).
    expect(
      screen.getByText(t('exports.baseGguf.needsImatrix', { types: 'IQ2_S' })),
    ).toBeInTheDocument()
    const start = screen.getByRole('button', {
      name: t('exports.baseGguf.start', { count: 19 }),
    })
    expect(start).toBeDisabled()

    await userEvent.click(screen.getByLabelText(t('exports.baseGguf.imatrix.enable')))
    await choose(t('exports.baseGguf.dataset'), /turkce-vikipedi/)
    await waitFor(async () =>
      expect(await optionsOf(t('exports.baseGguf.version'))).toContain('v2'),
    )
    expect(await optionsOf(t('exports.baseGguf.version'))).not.toContain('v1')
    await choose(t('exports.baseGguf.version'), /^v2$/)
    await userEvent.type(screen.getByLabelText(t('exports.baseGguf.prefix')), 'Akort-Bilge-9B-base')

    await waitFor(() => expect(start).toBeEnabled())
    await userEvent.click(start)
    await waitFor(() => expect(created).toHaveBeenCalled())
    const post = calls.find((call) => call.method === 'POST' && call.path === '/v1/exports')
    const body = post?.body as {
      base_model_id: string
      project_id: string
      target: string
      config: { quantizations: string[]; file_prefix: string; imatrix: Record<string, unknown> }
    }
    expect(body.base_model_id).toBe('bilge')
    expect(body.project_id).toBe('p-1')
    expect(body.target).toBe('gguf')
    expect(body.config.quantizations[0]).toBe('BF16')
    expect(body.config.quantizations).toContain('IQ2_S')
    expect(body.config.file_prefix).toBe('Akort-Bilge-9B-base')
    expect(body.config.imatrix).toEqual({
      dataset_version_id: 'v-ready',
      text_field: 'text',
      split: null,
      chunks: 200,
      context: 512,
    })
    expect(body.config).not.toHaveProperty('evaluation')
    // A single export by default: nothing is kept for a next part.
    expect(body.config).not.toHaveProperty('keep_series')
  })

  it('a large model is made in parts: the first keeps the conversion, the last deletes it', async () => {
    const { calls } = routes()
    renderWithProviders(
      <BaseModelGgufDialog open onClose={() => {}} projectId="p-1" onCreated={() => {}} />,
    )
    await waitFor(async () =>
      expect((await optionsOf(t('exports.baseGguf.model'))).join(' ')).toMatch(/Bilge-9B-base/),
    )
    await choose(t('exports.baseGguf.model'), /Bilge-9B-base/)
    // The release option only appears once keeping is on.
    expect(screen.queryByLabelText(t('exports.baseGguf.series.release'))).not.toBeInTheDocument()
    await userEvent.click(screen.getByLabelText(t('exports.baseGguf.series.keep')))
    expect(screen.getByText(t('exports.baseGguf.series.keepHint'))).toBeInTheDocument()

    const start = screen.getByRole('button', { name: /^Start|başlat$/ })
    await userEvent.click(start)
    await waitFor(() => expect(calls.some((call) => call.method === 'POST')).toBe(true))
    const first = calls.filter((call) => call.method === 'POST').at(-1)?.body as {
      config: Record<string, unknown>
    }
    expect(first.config).toMatchObject({ keep_series: true, release_series: false })

    await userEvent.click(screen.getByLabelText(t('exports.baseGguf.series.release')))
    await userEvent.click(start)
    await waitFor(() => expect(calls.filter((call) => call.method === 'POST')).toHaveLength(2))
    const last = calls.filter((call) => call.method === 'POST').at(-1)?.body as {
      config: Record<string, unknown>
    }
    expect(last.config).toMatchObject({ keep_series: true, release_series: true })
  })
  it('other GGUF files are compared on the evaluation text', async () => {
    const { calls } = routes()
    renderWithProviders(
      <BaseModelGgufDialog open onClose={() => {}} projectId="p-1" onCreated={() => {}} />,
    )
    await waitFor(async () =>
      expect((await optionsOf(t('exports.baseGguf.model'))).join(' ')).toMatch(/Bilge-9B-base/),
    )
    await choose(t('exports.baseGguf.model'), /Bilge-9B-base/)
    // They are measured on the evaluation text: the field appears once it is chosen.
    expect(screen.queryByLabelText(t('exports.baseGguf.compare.title'))).not.toBeInTheDocument()
    await userEvent.click(screen.getByLabelText(t('exports.baseGguf.evaluation.enable')))
    await choose(t('exports.baseGguf.dataset'), /turkce-vikipedi/)
    await waitFor(async () =>
      expect(await optionsOf(t('exports.baseGguf.version'))).toContain('v2'),
    )
    await choose(t('exports.baseGguf.version'), /^v2$/)

    const field = screen.getByLabelText(t('exports.baseGguf.compare.title'))
    const start = screen.getByRole('button', { name: /^Start|başlat$/ })
    await userEvent.type(field, 'unsloth/model.safetensors')
    expect(
      screen.getByText(
        t('exports.baseGguf.compare.invalid', { lines: 'unsloth/model.safetensors' }),
      ),
    ).toBeInTheDocument()
    expect(start).toBeDisabled()

    await userEvent.clear(field)
    await userEvent.type(
      field,
      'unsloth/gemma-4-12B-it-GGUF/gemma-4-12B-it-Q4_K_M.gguf{enter}' +
        'https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/blob/main/UD-Q4_K_M/x-00001-of-00002.gguf',
    )
    await waitFor(() => expect(start).toBeEnabled())
    await userEvent.click(start)
    await waitFor(() => expect(calls.some((call) => call.method === 'POST')).toBe(true))
    const body = calls.filter((call) => call.method === 'POST').at(-1)?.body as {
      config: Record<string, unknown>
    }
    expect(body.config.compare).toEqual([
      { repo_id: 'unsloth/gemma-4-12B-it-GGUF', file: 'gemma-4-12B-it-Q4_K_M.gguf' },
      { repo_id: 'unsloth/Qwen4-35B-A3B-GGUF', file: 'UD-Q4_K_M/x-00001-of-00002.gguf' },
    ])
  })
})
