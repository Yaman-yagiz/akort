import { Boxes, PackagePlus } from 'lucide-react'
import { useState } from 'react'
import { useTranslation } from 'react-i18next'
import { Link } from 'react-router-dom'
import { CreateVersionDialog } from '@/components/domain/CreateVersionDialog'
import { ModelsViewSwitch } from '@/components/domain/ModelsViewSwitch'
import { MockBadge, ModelStatusBadge } from '@/components/domain/StatusBadge'
import { PageBody, PageHeader } from '@/components/layout/AppShell'
import {
  Alert,
  Badge,
  Button,
  EmptyState,
  LoadingPanel,
  Panel,
  PanelBody,
  PanelHeader,
  Skeleton,
} from '@/components/ui'
import { PageError } from '@/components/domain/PageError'
import { useJobs, useModelVersions, useModels, type ModelListItem } from '@/hooks/queries'
import { formatDate, formatDecimal } from '@/lib/format'
import { metricLabel } from '@/lib/metrics'
import type { ModelVersion } from '@/lib/types'
import { useCan } from '@/store/auth'
import { useUiStore } from '@/store/ui'

function VersionRow({ version }: { version: ModelVersion }) {
  const { t } = useTranslation()
  return (
    <li>
      <Link
        to={`/app/models/versions/${version.id}`}
        className="flex items-center justify-between gap-2 rounded-sm border border-line bg-surface-sunken px-2.5 py-1.5 transition-colors hover:border-line-strong"
      >
        <span className="flex items-center gap-2">
          <span className="font-mono text-2xs text-ink">v{version.version_no}</span>
          <ModelStatusBadge status={version.status} />
          {version.is_mock && <MockBadge />}
        </span>
        {/* The primary metric is decided on the server (R11); a classifier shows
            f1_macro, not eval/loss. */}
        <span className="truncate font-mono text-2xs text-ink-faint">
          {version.primary_metric
            ? `${metricLabel(version.primary_metric.key)} ${formatDecimal(
                version.primary_metric.value,
                4,
              )}`
            : t('runDetail.notMeasured')}
        </span>
      </Link>
    </li>
  )
}

/**
 * All versions: only when the user asks, with a single request. Until the
 * request finishes a skeleton is shown ("No version yet." is NOT said).
 */
function AllVersions({ modelId }: { modelId: string }) {
  const { data, isLoading, error, refetch } = useModelVersions(modelId)
  if (isLoading) return <Skeleton className="h-16 w-full" />
  if (error || !data) return <PageError error={error} onRetry={() => void refetch()} />
  return (
    <ul className="space-y-1.5">
      {data.map((version) => (
        <VersionRow key={version.id} version={version} />
      ))}
    </ul>
  )
}

/**
 * The latest version comes with the list response (no request per row, BUG-ui-11).
 * If there are several versions, the count is written and "tumunu gor" opens them all;
 * the list used to be silently cut after the first five.
 */
function VersionSummary({ model }: { model: ModelListItem }) {
  const { t } = useTranslation()
  const [expanded, setExpanded] = useState(false)
  const count = model.version_count ?? 0
  const latest = model.latest_version
  if (!latest || count === 0) {
    return <p className="text-2xs text-ink-faint">{t('flows.models.noVersions')}</p>
  }
  const listId = `model-versions-${model.id}`
  return (
    <div className="space-y-1.5">
      <p className="text-2xs text-ink-faint">{t('models.versionCount', { count })}</p>
      {expanded ? (
        <div id={listId}>
          <AllVersions modelId={model.id} />
        </div>
      ) : (
        <ul className="space-y-1.5" id={listId}>
          <VersionRow version={latest} />
        </ul>
      )}
      {count > 1 && (
        <button
          type="button"
          className="text-2xs text-signal hover:underline"
          aria-expanded={expanded}
          aria-controls={listId}
          onClick={() => setExpanded((value) => !value)}
        >
          {expanded ? t('models.hideAllVersions') : t('models.showAllVersions', { count })}
        </button>
      )}
    </div>
  )
}

/**
 * Empty-state action: the path to creating a version from completed trainings.
 * The text used to say "tamamlanmis bir egitimden versiyon olusturun" but
 * there was no button that did it.
 */
function CompletedRunsPath({ projectId }: { projectId: string | null }) {
  const { t } = useTranslation()
  const can = useCan()
  const [jobId, setJobId] = useState<string | null>(null)
  const { data } = useJobs({
    project_id: projectId ?? undefined,
    status: ['completed'],
    limit: 5,
  })
  const jobs = data?.items ?? []

  return (
    <div className="w-full max-w-md space-y-3 text-left">
      {jobs.length > 0 && (
        <>
          <p className="label-caps">
            {t('flows.models.completedRuns', { count: data?.total ?? jobs.length })}
          </p>
          <ul className="divide-y divide-line rounded-panel border border-line">
            {jobs.map((job) => (
              <li key={job.id} className="flex items-center justify-between gap-2 px-3 py-2">
                <Link
                  to={`/app/runs/${job.id}`}
                  className="min-w-0 truncate font-mono text-xs text-ink hover:text-signal"
                >
                  {job.name}
                </Link>
                {can('model:write', job.project_id) && (
                  <Button size="sm" variant="secondary" onClick={() => setJobId(job.id)}>
                    <PackagePlus className="h-3.5 w-3.5" />
                    {t('models.createVersion')}
                  </Button>
                )}
              </li>
            ))}
          </ul>
        </>
      )}
      <div className="flex justify-center">
        <Link to={jobs.length > 0 ? '/app/runs' : '/app/runs/new'}>
          <Button size="sm" variant={jobs.length > 0 ? 'ghost' : 'primary'}>
            {jobs.length > 0 ? t('flows.models.goToRuns') : t('training.newRun')}
          </Button>
        </Link>
      </div>
      {jobId && <CreateVersionDialog open onClose={() => setJobId(null)} jobId={jobId} />}
    </div>
  )
}

export default function ModelsPage() {
  const { t } = useTranslation()
  const projectId = useUiStore((state) => state.activeProjectId)
  const { data, isLoading, error } = useModels({ project_id: projectId ?? undefined, limit: 100 })

  return (
    <>
      <PageHeader
        title={t('models.title')}
        description={t('models.subtitle')}
        actions={<ModelsViewSwitch active="models" />}
      />
      <PageBody className="space-y-4">
        {isLoading && <LoadingPanel rows={5} />}
        {error && <Alert tone="danger">{t('errors.unknown')}</Alert>}

        {data && data.items.length === 0 && (
          <Panel>
            <EmptyState
              icon={Boxes}
              title={t('models.emptyTitle')}
              description={t('models.emptyBody')}
              action={<CompletedRunsPath projectId={projectId} />}
            />
          </Panel>
        )}

        <div className="grid gap-4 md:grid-cols-2 xl:grid-cols-3">
          {data?.items.map((model) => (
            <Panel key={model.id}>
              <PanelHeader
                title={model.name}
                description={model.description ?? undefined}
                actions={<Badge tone="outline">{model.task_type}</Badge>}
              />
              <PanelBody className="space-y-3">
                <VersionSummary model={model} />
                <p className="text-2xs text-ink-faint">{formatDate(model.created_at)}</p>
              </PanelBody>
            </Panel>
          ))}
        </div>
      </PageBody>
    </>
  )
}
