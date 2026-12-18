import { Plus, Tags } from 'lucide-react'
import { useState } from 'react'
import { useTranslation } from 'react-i18next'
import { Link } from 'react-router-dom'
import { PageBody, PageHeader } from '@/components/layout/AppShell'
import {
  Alert,
  Badge,
  Button,
  Checkbox,
  Dialog,
  EmptyState,
  Field,
  Input,
  LoadingPanel,
  Panel,
  PanelBody,
  PanelHeader,
  Select,
  toast,
} from '@/components/ui'
import { useDatasetVersions, useDatasets, useLabelProjects } from '@/hooks/queries'
import { ApiError, api } from '@/lib/api'
import { formatDate } from '@/lib/format'
import { useAuthStore } from '@/store/auth'
import { useUiStore } from '@/store/ui'

const LABEL_STATUSES = ['active', 'completed', 'archived'] as const

function isLabelStatus(value: string): value is (typeof LABEL_STATUSES)[number] {
  return (LABEL_STATUSES as readonly string[]).includes(value)
}

export default function LabelingPage() {
  const { t } = useTranslation()
  const projectId = useUiStore((state) => state.activeProjectId)
  const canManage = useAuthStore((state) => state.can('labeling:manage', projectId))
  const { data: labelProjects, isLoading, refetch } = useLabelProjects(projectId ?? undefined)
  const { data: datasets } = useDatasets({ project_id: projectId ?? undefined, limit: 100 })

  const [open, setOpen] = useState(false)
  const [name, setName] = useState('')
  const [kind, setKind] = useState<'text-classification' | 'transcript-correction'>(
    'text-classification',
  )
  const [datasetId, setDatasetId] = useState('')
  const [versionId, setVersionId] = useState('')
  const [labels, setLabels] = useState('')
  const [multiLabel, setMultiLabel] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const { data: versions } = useDatasetVersions(datasetId || undefined)

  // A user who cancels and reopens should not see the previous attempt's error.
  function close() {
    setOpen(false)
    setError(null)
  }

  async function handleCreate() {
    if (!projectId || !versionId) return
    setError(null)
    try {
      const schema =
        kind === 'text-classification'
          ? {
              labels: labels
                .split(',')
                .map((label) => label.trim())
                .filter(Boolean),
              multi_label: multiLabel,
              version: '1',
            }
          : { language: 'tr', version: '1' }
      await api.post('/v1/labeling/projects', {
        project_id: projectId,
        name,
        kind,
        source_dataset_version_id: versionId,
        label_schema: schema,
      })
      // The success notice used to be the button label ("Etiketleme projesi olustur").
      toast('ok', t('labeling.created'))
      setOpen(false)
      setName('')
      setLabels('')
      void refetch()
    } catch (exception) {
      setError(exception instanceof ApiError ? exception.message : t('errors.unknown'))
    }
  }

  return (
    <>
      <PageHeader
        title={t('labeling.title')}
        description={t('labeling.subtitle')}
        actions={
          canManage && (
            <Button size="sm" variant="primary" onClick={() => setOpen(true)}>
              <Plus className="h-3.5 w-3.5" />
              {t('labeling.create')}
            </Button>
          )
        }
      />
      <PageBody className="space-y-4">
        {isLoading && <LoadingPanel rows={4} />}

        {labelProjects && labelProjects.length === 0 && (
          <Panel>
            <EmptyState
              icon={Tags}
              title={t('labeling.emptyTitle')}
              description={t('labeling.emptyBody')}
              action={
                canManage && (
                  <Button size="sm" variant="primary" onClick={() => setOpen(true)}>
                    {t('labeling.create')}
                  </Button>
                )
              }
            />
          </Panel>
        )}

        <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-3">
          {labelProjects?.map((project) => (
            <Panel key={project.id}>
              <PanelHeader
                title={project.name}
                description={t(`labeling.kinds.${project.kind}`, { defaultValue: project.kind })}
                actions={
                  // A translated badge instead of the raw status ("active").
                  <Badge
                    tone={
                      project.status === 'completed'
                        ? 'ok'
                        : project.status === 'archived'
                          ? 'outline'
                          : 'signal'
                    }
                  >
                    {isLabelStatus(project.status)
                      ? t(`labeling.statuses.${project.status}`)
                      : project.status}
                  </Badge>
                }
              />
              <PanelBody className="space-y-3">
                {project.label_schema_json.labels && (
                  <div className="flex flex-wrap gap-1">
                    {project.label_schema_json.labels.slice(0, 8).map((label) => (
                      <Badge key={label} tone="outline">
                        {label}
                      </Badge>
                    ))}
                  </div>
                )}
                <p className="text-2xs text-ink-faint">{formatDate(project.created_at)}</p>
                <Link to={`/app/labeling/${project.id}`}>
                  <Button size="sm" variant="secondary" className="w-full">
                    {t('labeling.annotate')}
                  </Button>
                </Link>
              </PanelBody>
            </Panel>
          ))}
        </div>
      </PageBody>

      <Dialog
        open={open}
        onClose={close}
        title={t('labeling.create')}
        footer={
          <>
            <Button variant="ghost" onClick={close}>
              {t('app.cancel')}
            </Button>
            <Button
              variant="primary"
              disabled={
                !name.trim() || !versionId || (kind === 'text-classification' && !labels.trim())
              }
              onClick={handleCreate}
            >
              {t('app.create')}
            </Button>
          </>
        }
      >
        <div className="space-y-4">
          {error && <Alert tone="danger">{error}</Alert>}
          <Field label={t('labeling.projectName')} required>
            <Input value={name} onChange={(event) => setName(event.target.value)} />
          </Field>
          <Field label={t('labeling.kind')} required>
            <Select
              value={kind}
              onChange={(event) =>
                setKind(event.target.value as 'text-classification' | 'transcript-correction')
              }
            >
              <option value="text-classification">{t('labeling.kinds.text-classification')}</option>
              <option value="transcript-correction">
                {t('labeling.kinds.transcript-correction')}
              </option>
            </Select>
          </Field>
          <Field label={t('datasets.title')} required>
            <Select
              value={datasetId}
              onChange={(event) => {
                setDatasetId(event.target.value)
                setVersionId('')
              }}
            >
              <option value="">—</option>
              {datasets?.items.map((dataset) => (
                <option key={dataset.id} value={dataset.id}>
                  {dataset.name}
                </option>
              ))}
            </Select>
          </Field>
          <Field label={t('labeling.sourceVersion')} required>
            <Select value={versionId} onChange={(event) => setVersionId(event.target.value)}>
              <option value="">—</option>
              {versions
                ?.filter((version) => version.status === 'ready')
                .map((version) => (
                  <option key={version.id} value={version.id}>
                    v{version.version_no}
                  </option>
                ))}
            </Select>
          </Field>
          {kind === 'text-classification' && (
            <>
              <Field label={t('labeling.labels')} hint={t('labeling.labelsHint')} required>
                <Input
                  value={labels}
                  onChange={(event) => setLabels(event.target.value)}
                  placeholder="benign, sql_injection, xss"
                />
              </Field>
              <Checkbox
                checked={multiLabel}
                onChange={(event) => setMultiLabel(event.target.checked)}
                label={t('labeling.multiLabel')}
              />
            </>
          )}
        </div>
      </Dialog>
    </>
  )
}
