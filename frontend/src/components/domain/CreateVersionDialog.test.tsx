import { screen, waitFor, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { Route, Routes } from 'react-router-dom'
import { beforeEach, describe, expect, it } from 'vitest'
import i18n from '@/i18n'
import { renderWithProviders } from '@/test/utils'
import { CreateVersionDialog } from './CreateVersionDialog'
import {
  CHECKPOINTS,
  JOB_ID,
  PROJECT_ID,
  RUN_ID,
  makeJob,
  apiError,
  page,
  signInAsResearcher,
  stubApi,
} from './lifecycle.testing'

const t = (key: string) => i18n.t(key)

const MODEL = {
  id: 'model-1',
  project_id: PROJECT_ID,
  name: 'log-siniflandirici',
  description: null,
  base_model_id: 'bm-1',
  task_type: 'text-classification',
  modality: 'text',
  created_at: '2026-09-20T10:00:00Z',
}

function routes(job = makeJob(), models: unknown[] = []) {
  return stubApi({
    [`/v1/training/jobs/${JOB_ID}`]: job,
    [`/v1/runs/${RUN_ID}/checkpoints`]: CHECKPOINTS,
    '/v1/models': page(models),
    'POST /v1/model-versions': { id: 'ver-new', version_no: 1 },
  })
}

function mount(checkpointId?: string) {
  return renderWithProviders(
    <Routes>
      <Route
        path="/here"
        element={
          <CreateVersionDialog open onClose={() => {}} jobId={JOB_ID} checkpointId={checkpointId} />
        }
      />
      <Route path="/app/models/versions/:id" element={<p>versiyon sayfasi</p>} />
    </Routes>,
    { route: '/here' },
  )
}

async function submit() {
  const button = within(screen.getByRole('dialog')).getByRole('button', {
    name: t('models.createVersion'),
  })
  await waitFor(() => expect(button).toBeEnabled())
  await userEvent.click(button)
}

describe('Versiyon olustur diyalogu', () => {
  beforeEach(() => signInAsResearcher())

  it('modeli olmayan kosu: yeni model adi kosunun adi, en iyi checkpoint secili', async () => {
    const { calls } = routes()
    mount()
    expect(await screen.findByDisplayValue('log-siniflandirici')).toBeInTheDocument()
    // Without an existing model, "Existing model" cannot be selected.
    expect(screen.getByRole('radio', { name: t('flows.createVersion.existing') })).toBeDisabled()
    await submit()

    await waitFor(() => expect(screen.getByText('versiyon sayfasi')).toBeInTheDocument())
    const post = calls.find((call) => call.method === 'POST')
    expect(post?.path).toBe('/v1/model-versions')
    expect(post?.body).toEqual({
      source_run_id: RUN_ID,
      source_checkpoint_id: 'ckpt-100',
      model_name: 'log-siniflandirici',
      notes: null,
    })
  })

  it('kosu bir modele bagliysa o model ve satirdan gelen checkpoint kullanilir', async () => {
    const { calls } = routes(makeJob({ fine_tuned_model_id: 'model-1' }), [MODEL])
    mount('ckpt-150')
    await screen.findByRole('radio', { name: t('flows.createVersion.existing') })
    await waitFor(() =>
      expect(
        screen.getByRole('radio', { name: t('flows.createVersion.existing') }),
      ).toHaveAttribute('aria-checked', 'true'),
    )
    await submit()
    await waitFor(() => expect(calls.some((call) => call.method === 'POST')).toBe(true))
    expect(calls.find((call) => call.method === 'POST')?.body).toEqual({
      source_run_id: RUN_ID,
      source_checkpoint_id: 'ckpt-150',
      fine_tuned_model_id: 'model-1',
      notes: null,
    })
  })

  it('model, checkpoint ve not secimi gonderilen govdeye yansir', async () => {
    const other = { ...MODEL, id: 'model-2', name: 'alarm-onceligi' }
    const { calls } = routes(makeJob(), [MODEL, other])
    mount()
    // With an existing model the default is "existing model", with the first model selected.
    const modelSelect = await screen.findByRole('button', {
      name: new RegExp(`^${t('models.name')}`),
    })
    expect(modelSelect).toHaveTextContent('log-siniflandirici · text-classification')
    await userEvent.click(modelSelect)
    await userEvent.click(
      await screen.findByRole('option', { name: 'alarm-onceligi · text-classification' }),
    )
    await userEvent.click(
      screen.getByRole('button', { name: new RegExp(`^${t('models.sourceCheckpoint')}`) }),
    )
    await userEvent.click(await screen.findByRole('option', { name: /^step-50/ }))
    await userEvent.type(
      screen.getByRole('textbox', { name: t('flows.createVersion.notes') }),
      '  pilot surumu  ',
    )
    await submit()
    await waitFor(() => expect(screen.getByText('versiyon sayfasi')).toBeInTheDocument())
    expect(calls.find((call) => call.method === 'POST')?.body).toEqual({
      source_run_id: RUN_ID,
      source_checkpoint_id: 'ckpt-50',
      fine_tuned_model_id: 'model-2',
      notes: 'pilot surumu',
    })
  })

  it('yeni model adi bosaltilinca gonderilemez; ret mesaji diyalogda kalir', async () => {
    stubApi({
      [`/v1/training/jobs/${JOB_ID}`]: makeJob(),
      [`/v1/runs/${RUN_ID}/checkpoints`]: CHECKPOINTS,
      '/v1/models': page([]),
      'POST /v1/model-versions': apiError(
        409,
        'version_create_refused',
        'Bu adla bir model baska projede var.',
      ),
    })
    mount()
    const nameInput = await screen.findByDisplayValue('log-siniflandirici')
    const button = within(screen.getByRole('dialog')).getByRole('button', {
      name: t('models.createVersion'),
    })
    await userEvent.clear(nameInput)
    expect(screen.getByText(t('validation.required'))).toBeInTheDocument()
    expect(button).toBeDisabled()

    await userEvent.type(nameInput, 'soc-v2')
    await submit()
    expect(await screen.findByText('Bu adla bir model baska projede var.')).toBeInTheDocument()
    // On error there is no redirect; the dialog stays open.
    expect(screen.queryByText('versiyon sayfasi')).toBeNull()
    expect(screen.getByRole('dialog')).toBeInTheDocument()
  })

  it('checkpoint yoksa neden soylenir ve gonderilemez', async () => {
    stubApi({
      [`/v1/training/jobs/${JOB_ID}`]: makeJob(),
      [`/v1/runs/${RUN_ID}/checkpoints`]: [],
      '/v1/models': page([]),
    })
    mount()
    expect(await screen.findByText(t('flows.createVersion.noCheckpoint'))).toBeInTheDocument()
    expect(
      within(screen.getByRole('dialog')).getByRole('button', { name: t('models.createVersion') }),
    ).toBeDisabled()
  })
})
