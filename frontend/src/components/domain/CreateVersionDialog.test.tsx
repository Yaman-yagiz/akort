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

describe('Create version dialog', () => {
  beforeEach(() => signInAsResearcher())

  it("run without a model: the new model name is the run's name, the best checkpoint is selected", async () => {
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

  it('if the run is linked to a model, that model and the checkpoint from the row are used', async () => {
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

  it('the model, checkpoint and note choices are reflected in the submitted body', async () => {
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

  it('cannot submit when the new model name is cleared; the rejection message stays in the dialog', async () => {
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

  it('without a checkpoint the reason is stated and nothing can be submitted', async () => {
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
