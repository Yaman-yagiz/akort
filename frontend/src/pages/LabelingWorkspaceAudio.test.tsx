import { screen, waitFor } from '@testing-library/react'
import { Route, Routes } from 'react-router-dom'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import LabelingWorkspacePage from './LabelingWorkspacePage'
import i18n from '@/i18n'
import { renderWithProviders } from '@/test/utils'
import { apiError, signInAsResearcher, stubApi } from '@/components/domain/lifecycle.testing'

const LP = 'lp-1'
const TASK = 'task-1'
const SIGNED = 'https://akort.ofis:9443/datasets/projects/p1/kayit_0.wav?X-Amz-Signature=abc'

const project = {
  id: LP,
  project_id: 'p1',
  name: 'Transkript',
  description: null,
  kind: 'transcript-correction',
  source_dataset_version_id: 'v1',
  label_schema_json: { language: 'tr' },
  guideline_md: null,
  status: 'active',
  created_at: '2026-01-01T00:00:00Z',
  progress: { total: 1, counts: {}, annotated: 0, progress: 0 },
}

const task = {
  id: TASK,
  label_project_id: LP,
  order_index: 0,
  payload_json: { audio_path: 'kayit_0.wav', text: 'ham transkript' },
  status: 'pending',
}

function mount(audio: unknown) {
  const api = stubApi({
    [`/v1/labeling/projects/${LP}`]: project,
    [`/v1/labeling/projects/${LP}/next-task`]: task,
    [`/v1/labeling/tasks/${TASK}/audio-url`]: audio,
  })
  const view = renderWithProviders(
    <Routes>
      <Route path="/app/labeling/:labelProjectId" element={<LabelingWorkspacePage />} />
    </Routes>,
    { route: `/app/labeling/${LP}` },
  )
  return { api, ...view }
}

describe('Transcript player', () => {
  beforeEach(() => signInAsResearcher())
  afterEach(() => vi.unstubAllGlobals())

  it('plays the audio from a time-limited address fetched with credentials, not from the API redirect', async () => {
    const { api, container } = mount({ url: SIGNED, expires_in: 900 })
    await waitFor(() => expect(container.querySelector('audio')?.getAttribute('src')).toBe(SIGNED))
    // `<audio src="/api/...">` does not send Authorization; that path is never used.
    expect(container.querySelector('audio[src^="/api/"]')).toBeNull()
    expect(api.calls.some((call) => call.path === `/v1/labeling/tasks/${TASK}/audio-url`)).toBe(
      true,
    )
  })

  it('shows the reason when the address cannot be fetched', async () => {
    mount(() => apiError(404, 'not_found', 'Ses dosyasi veri seti versiyonunda bulunamadi.'))
    expect(
      await screen.findByText('Ses dosyasi veri seti versiyonunda bulunamadi.'),
    ).toBeInTheDocument()
    expect(i18n.t('labeling.audioUnavailable')).not.toBe('labeling.audioUnavailable')
  })
})
