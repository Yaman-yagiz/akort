import { PackagePlus } from 'lucide-react'
import { useMemo, useState } from 'react'
import { useTranslation } from 'react-i18next'
import { useNavigate } from 'react-router-dom'
import {
  Alert,
  Button,
  Dialog,
  Field,
  Input,
  LoadingPanel,
  Select,
  SegmentedControl,
  Textarea,
  toast,
} from '@/components/ui'
import { useCreateModelVersion, useJob, useModels, useRunCheckpoints } from '@/hooks/queries'
import { ApiError } from '@/lib/api'
import { formatDecimal, formatNumber } from '@/lib/format'
import { metricLabel } from '@/lib/metrics'
import type { Uuid } from '@/lib/types'
import { orderCheckpoints } from './lifecycle'

interface Props {
  open: boolean
  onClose: () => void
  jobId: Uuid
  /** Preselected checkpoint (if opened from a checkpoint row). */
  checkpointId?: Uuid | null
}

/**
 * Create a model version from a run (R4).
 *
 * A version was only created if the "name of the model to produce" was written
 * BEFORE training; a user who left the name empty could not get their finished
 * run into the registry. If there is no model a name is typed, and the server
 * creates the model from the run's template (task type, base model). The best
 * checkpoint is selected by default.
 */
export function CreateVersionDialog(props: Props) {
  if (!props.open) return null
  return <CreateVersionForm {...props} />
}

function CreateVersionForm({ onClose, jobId, checkpointId }: Props) {
  const { t } = useTranslation()
  const navigate = useNavigate()
  const create = useCreateModelVersion()
  const { data: job } = useJob(jobId)
  const runId = job?.run?.id
  const { data: checkpoints, isLoading: checkpointsLoading } = useRunCheckpoints(runId, {
    enabled: Boolean(runId),
  })
  // The dialog usually opens from the run page; the job is already in the cache.
  const { data: models } = useModels({ project_id: job?.project_id, limit: 200 })
  const projectModels = useMemo(
    () => (job ? (models?.items ?? []).filter((model) => model.project_id === job.project_id) : []),
    [job, models],
  )

  const ordered = useMemo(() => orderCheckpoints(checkpoints ?? []), [checkpoints])
  const [checkpointChoice, setCheckpointChoice] = useState(checkpointId ?? '')
  const selectedCheckpoint = checkpointChoice || ordered[0]?.id || ''

  const linkedModel = job?.fine_tuned_model_id ?? null
  const [modeChoice, setModeChoice] = useState<'existing' | 'new' | null>(null)
  const mode = modeChoice ?? (linkedModel || projectModels.length > 0 ? 'existing' : 'new')
  const [modelChoice, setModelChoice] = useState('')
  const selectedModel = modelChoice || linkedModel || projectModels[0]?.id || ''
  const [name, setName] = useState<string | null>(null)
  const modelName = name ?? job?.name ?? ''
  const [notes, setNotes] = useState('')
  const [error, setError] = useState<string | null>(null)

  const canSubmit =
    Boolean(runId && selectedCheckpoint) &&
    (mode === 'new' ? modelName.trim().length > 0 : Boolean(selectedModel)) &&
    !create.isPending

  async function submit() {
    if (!runId) return
    setError(null)
    try {
      const version = await create.mutateAsync({
        source_run_id: runId,
        source_checkpoint_id: selectedCheckpoint || null,
        ...(mode === 'new'
          ? { model_name: modelName.trim() }
          : { fine_tuned_model_id: selectedModel }),
        notes: notes.trim() || null,
      })
      toast('ok', t('flows.createVersion.created', { version: version.version_no }))
      onClose()
      navigate(`/app/models/versions/${version.id}`)
    } catch (exception) {
      setError(exception instanceof ApiError ? exception.message : t('errors.unknown'))
    }
  }

  return (
    <Dialog
      open
      onClose={onClose}
      title={t('models.createVersion')}
      description={job ? t('flows.createVersion.description', { run: job.name }) : undefined}
      footer={
        <>
          <Button variant="ghost" onClick={onClose}>
            {t('app.cancel')}
          </Button>
          <Button
            variant="primary"
            disabled={!canSubmit}
            loading={create.isPending}
            onClick={submit}
          >
            <PackagePlus className="h-3.5 w-3.5" />
            {t('models.createVersion')}
          </Button>
        </>
      }
    >
      {!job || checkpointsLoading ? (
        <LoadingPanel rows={3} />
      ) : (
        <div className="space-y-4">
          {error && <Alert tone="danger">{error}</Alert>}
          {job.is_mock && <Alert tone="warn">{t('models.mockCannotPromote')}</Alert>}

          <Field label={t('flows.createVersion.model')} required>
            <SegmentedControl
              aria-label={t('flows.createVersion.model')}
              size="sm"
              value={mode}
              onValueChange={setModeChoice}
              options={[
                {
                  value: 'existing',
                  label: t('flows.createVersion.existing'),
                  disabled: projectModels.length === 0,
                },
                { value: 'new', label: t('flows.createVersion.new') },
              ]}
            />
          </Field>

          {mode === 'existing' ? (
            <Field label={t('models.name')} required>
              <Select
                value={selectedModel}
                onChange={(event) => setModelChoice(event.target.value)}
              >
                {projectModels.map((model) => (
                  <option key={model.id} value={model.id}>
                    {`${model.name} · ${model.task_type}`}
                  </option>
                ))}
              </Select>
            </Field>
          ) : (
            <Field
              label={t('models.name')}
              required
              hint={t('flows.createVersion.newHint')}
              error={modelName.trim() ? undefined : t('validation.required')}
            >
              <Input
                value={modelName}
                maxLength={160}
                onChange={(event) => setName(event.target.value)}
              />
            </Field>
          )}

          {ordered.length === 0 ? (
            <Alert tone="warn" title={t('flows.createVersion.noCheckpoint')}>
              {t('flows.createVersion.noCheckpointHint')}
            </Alert>
          ) : (
            <Field label={t('models.sourceCheckpoint')} required>
              <Select
                value={selectedCheckpoint}
                onChange={(event) => setCheckpointChoice(event.target.value)}
              >
                {ordered.map((checkpoint) => (
                  <option key={checkpoint.id} value={checkpoint.id}>
                    {[
                      `step-${formatNumber(checkpoint.step)}`,
                      checkpoint.metric_key && checkpoint.metric_value !== null
                        ? `${metricLabel(checkpoint.metric_key)} ${formatDecimal(checkpoint.metric_value, 4)}`
                        : null,
                      checkpoint.is_best ? t('training.checkpointBest') : null,
                    ]
                      .filter(Boolean)
                      .join(' · ')}
                  </option>
                ))}
              </Select>
            </Field>
          )}

          <Field label={t('flows.createVersion.notes')}>
            <Textarea
              value={notes}
              rows={2}
              maxLength={4000}
              className="font-sans text-sm"
              onChange={(event) => setNotes(event.target.value)}
            />
          </Field>
        </div>
      )}
    </Dialog>
  )
}
