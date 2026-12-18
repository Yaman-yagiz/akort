import { screen, waitFor } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { Route, Routes } from 'react-router-dom'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import LabelingWorkspacePage from './LabelingWorkspacePage'
import i18n from '@/i18n'
import { renderWithProviders } from '@/test/utils'
import { signInAsResearcher, stubApi } from '@/components/domain/lifecycle.testing'

const t = (key: string, options?: Record<string, unknown>) => i18n.t(key, options)

const LP = 'lp-judge'
const TASK = 'task-j1'

const project = {
  id: LP,
  project_id: 'p1',
  name: 'Yargic referansi - destek',
  description: null,
  kind: 'judge-score',
  source_dataset_version_id: 'v1',
  source_eval_run_id: 'eval-9',
  label_schema_json: { scale: [1, 5], criterion: 'dogruluk', version: '1' },
  guideline_md: null,
  status: 'active',
  created_at: '2026-01-01T00:00:00Z',
  progress: { total: 2, counts: {}, annotated: 0, progress: 0 },
}

const task = {
  id: TASK,
  label_project_id: LP,
  order_index: 0,
  payload_json: {
    text: 'Sifre nasil sifirlanir?',
    reference: 'Ayarlar > Guvenlik > Sifirla.',
    answer: 'Ayarlardan guvenlik bolumune girin.',
  },
  status: 'pending',
}

function mount() {
  const api = stubApi({
    [`/v1/labeling/projects/${LP}`]: project,
    [`/v1/labeling/projects/${LP}/next-task`]: task,
    [`POST /v1/labeling/tasks/${TASK}/annotate`]: { ok: true },
    [`POST /v1/labeling/projects/${LP}/judge-agreement`]: { kappa: 0.62 },
  })
  renderWithProviders(
    <Routes>
      <Route path="/app/labeling/:labelProjectId" element={<LabelingWorkspacePage />} />
      <Route path="/app/evaluations/:evalRunId" element={<p>degerlendirme-sayfasi</p>} />
    </Routes>,
    { route: `/app/labeling/${LP}` },
  )
  return api
}

describe('Judge reference labeling', () => {
  beforeEach(() => signInAsResearcher())
  afterEach(() => vi.unstubAllGlobals())

  it('the question, reference and answer are visible; the score chosen from the scale is sent', async () => {
    // There was no scoring UI for this type: a human reference could not be produced.
    const { calls } = mount()
    expect(await screen.findByText('Sifre nasil sifirlanir?')).toBeInTheDocument()
    expect(screen.getByText('Ayarlar > Guvenlik > Sifirla.')).toBeInTheDocument()
    expect(screen.getByText('dogruluk')).toBeInTheDocument()
    const save = screen.getByRole('button', { name: new RegExp(t('labeling.annotate')) })
    expect(save).toBeDisabled()
    const group = screen.getByRole('group', { name: t('labeling.judgeScore') })
    expect(group.querySelectorAll('button')).toHaveLength(5)
    await userEvent.click(screen.getByRole('button', { name: '4' }))
    await userEvent.click(save)
    await waitFor(() =>
      expect(
        (
          calls.find((call) => call.path === `/v1/labeling/tasks/${TASK}/annotate`)?.body as {
            value: unknown
          }
        )?.value,
      ).toEqual({ score: 4 }),
    )
  })

  it('agreement is computed and it goes to the source evaluation', async () => {
    mount()
    await userEvent.click(
      await screen.findByRole('button', { name: t('labeling.judgeAgreementCompute') }),
    )
    expect(await screen.findByText('degerlendirme-sayfasi')).toBeInTheDocument()
  })
})
