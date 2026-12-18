import { screen, waitFor, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { Route, Routes } from 'react-router-dom'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import InferencePage from './InferencePage'
import { useToastStore } from '@/components/ui/feedback'
import i18n from '@/i18n'
import type { InferenceSession } from '@/lib/types'
import { findRawKeys } from '@/test/rawKeys'
import { renderWithProviders } from '@/test/utils'
import {
  PROJECT_ID,
  apiError,
  page,
  signInAsResearcher,
  stubApi,
} from '@/components/domain/lifecycle.testing'
import { useUiStore } from '@/store/ui'

const t = (key: string, options?: Record<string, unknown>) => i18n.t(key, options)

const OPTIONS = {
  supported: true,
  engine: 'vllm',
  reason: null,
  unified_memory: true,
  memory_fraction_cap: 0.8,
  resident_fraction: 0.3,
  default_ttl_minutes: 120,
  max_ttl_minutes: 1440,
  presets: [],
  servable_tasks: ['llm-sft'],
  min_job_fraction: 0.15,
}

function session(overrides: Partial<InferenceSession>): InferenceSession {
  return {
    id: 'sess-1',
    project_id: PROJECT_ID,
    name: 'qwen deneme',
    base_model_id: 'bm-1',
    model_version_id: null,
    source_json: { kind: 'base_model', label: 'Qwen2.5 0.5B Instruct', base_model_ref: 'q' },
    engine: 'vllm',
    provider_kind: 'local-process',
    config_json: {},
    served_model_name: 'qwen',
    status: 'ready',
    ttl_minutes: 120,
    expires_at: new Date(Date.now() + 45 * 60_000).toISOString(),
    started_at: '2026-10-01T10:00:00Z',
    ready_at: '2026-10-01T10:00:20Z',
    stopped_at: null,
    stop_requested_at: null,
    memory_fraction: 0.3,
    load_seconds: 19.6,
    error_code: null,
    error_message: null,
    failure: null,
    created_at: '2026-10-01T10:00:00Z',
    base_path: '/api/v1/inference/sessions/sess-1/v1',
    ...overrides,
  } as InferenceSession
}

function mount() {
  return renderWithProviders(
    <Routes>
      <Route path="/app/inference" element={<InferencePage />} />
      <Route path="/app/inference/:sessionId" element={<p>oturum sayfasi</p>} />
    </Routes>,
    { route: '/app/inference' },
  )
}

describe('Inference list: actions', () => {
  beforeEach(() => {
    signInAsResearcher()
    useUiStore.setState({ activeProjectId: PROJECT_ID })
    useToastStore.setState({ toasts: [] })
  })
  afterEach(() => {
    useUiStore.setState({ activeProjectId: null })
    vi.unstubAllGlobals()
  })

  it('the new session dialog opens and closes on cancel; the memory share summary is visible', async () => {
    stubApi({
      '/v1/inference/options': OPTIONS,
      '/v1/inference/sessions': page([session({})]),
      '/v1/base-models': page([]),
      '/v1/models': page([]),
      '/v1/model-versions': page([]),
    })
    mount()
    expect(
      await screen.findByText(t('inference.memory.used', { used: '30%', cap: '80%' }), {
        exact: false,
      }),
    ).toBeInTheDocument()
    await userEvent.click(screen.getByRole('button', { name: t('inference.newSession') }))
    const dialog = await screen.findByRole('dialog', { name: t('inference.form.title') })
    expect(findRawKeys(dialog)).toEqual([])
    await userEvent.click(within(dialog).getByRole('button', { name: t('app.cancel') }))
    expect(screen.queryByRole('dialog')).toBeNull()
  })

  it('clicking a row opens the session page', async () => {
    stubApi({
      '/v1/inference/options': OPTIONS,
      '/v1/inference/sessions': page([session({})]),
    })
    mount()
    await userEvent.click(await screen.findByText('Qwen2.5 0.5B Instruct'))
    expect(await screen.findByText('oturum sayfasi')).toBeInTheDocument()
  })

  it("re-prepare: a notification on success, the server's reason on rejection; the list stays open", async () => {
    let refuse = true
    const { calls } = stubApi({
      '/v1/inference/options': OPTIONS,
      '/v1/inference/sessions': page([session({ status: 'failed' })]),
      'POST /v1/inference/sessions/sess-1/relaunch': () =>
        refuse
          ? apiError(409, 'session_memory_full', 'Bellek dolu: once bir oturumu durdurun.')
          : session({ id: 'sess-2', status: 'queued' }),
    })
    mount()
    await userEvent.click(await screen.findByRole('button', { name: t('inference.relaunch') }))
    await waitFor(() =>
      expect(useToastStore.getState().toasts.at(-1)).toMatchObject({
        tone: 'danger',
        title: 'Bellek dolu: once bir oturumu durdurun.',
      }),
    )
    refuse = false
    await userEvent.click(screen.getByRole('button', { name: t('inference.relaunch') }))
    await waitFor(() =>
      expect(useToastStore.getState().toasts.at(-1)).toMatchObject({
        tone: 'ok',
        title: t('inference.relaunched'),
      }),
    )
    // The button does not trigger the row click: the user stays on the list.
    expect(screen.queryByText('oturum sayfasi')).toBeNull()
    expect(
      calls.filter((call) => call.path === '/v1/inference/sessions/sess-1/relaunch'),
    ).toHaveLength(2)
  })

  it('retry is offered if the list fails to load', async () => {
    let fail = true
    stubApi({
      '/v1/inference/options': OPTIONS,
      '/v1/inference/sessions': () =>
        fail ? apiError(503, 'sessions_unavailable', 'Oturum listesi okunamadi.') : page([]),
    })
    mount()
    const retry = await screen.findByRole('button', { name: t('app.retry') })
    fail = false
    await userEvent.click(retry)
    expect(await screen.findByText(t('inference.empty'))).toBeInTheDocument()
  })
})
