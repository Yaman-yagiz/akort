import { GitCompare } from 'lucide-react'
import { useState } from 'react'
import { useTranslation } from 'react-i18next'
import {
  Button,
  EmptyState,
  LoadingPanel,
  Panel,
  PanelHeader,
  SelectCheckbox,
} from '@/components/ui'
import { PageError } from '@/components/domain/PageError'
import { PrimaryMetricValue } from '@/components/domain/PrimaryMetricValue'
import { useJobs } from '@/hooks/queries'
import { formatRelative } from '@/lib/format'
import { cn } from '@/lib/utils'
import { useUiStore } from '@/store/ui'

const MAX = 5

/**
 * Empty state of the comparison page: a picker over the latest completed runs.
 *
 * The empty page used to say only "En fazla 5 calistirma secebilirsiniz";
 * there was no picker and the user had to go back to Trainings.
 */
export function RunPicker({
  initial,
  onCompare,
}: {
  initial: string[]
  onCompare: (jobIds: string[]) => void
}) {
  const { t } = useTranslation()
  const projectId = useUiStore((state) => state.activeProjectId)
  const [selected, setSelected] = useState<string[]>(initial.slice(0, MAX))
  const { data, isLoading, error, refetch } = useJobs({
    project_id: projectId ?? undefined,
    status: ['completed'],
    limit: 20,
  })

  const toggle = (id: string, checked: boolean) =>
    setSelected((previous) =>
      checked
        ? previous.includes(id) || previous.length >= MAX
          ? previous
          : [...previous, id]
        : previous.filter((item) => item !== id),
    )

  const full = selected.length >= MAX

  return (
    <Panel>
      <PanelHeader
        title={t('insights.compare.pickTitle')}
        description={t('insights.compare.pickBody')}
        actions={
          <Button
            size="sm"
            variant="primary"
            disabled={selected.length < 2}
            onClick={() => onCompare(selected)}
          >
            <GitCompare className="h-3.5 w-3.5" />
            {t('insights.runs.compareSelected', { count: selected.length })}
          </Button>
        }
      />
      {isLoading && <LoadingPanel rows={4} className="m-4" />}
      {error && !data && <PageError error={error} onRetry={() => void refetch()} />}
      {data && data.items.length === 0 && (
        <EmptyState icon={GitCompare} title={t('insights.compare.pickEmpty')} />
      )}
      {data && data.items.length > 0 && (
        <>
          <p className="label-caps px-4 pt-3">{t('insights.compare.pickRecent')}</p>
          <ul className="divide-y divide-line/60">
            {data.items.map((job) => {
              const checked = selected.includes(job.id)
              return (
                <li
                  key={job.id}
                  onClick={() => (checked || !full) && toggle(job.id, !checked)}
                  className={cn(
                    'flex cursor-pointer items-center gap-3 px-4 py-2.5 hover:bg-surface-raised',
                    checked && 'bg-signal/5',
                  )}
                >
                  <SelectCheckbox
                    checked={checked}
                    disabled={!checked && full}
                    title={!checked && full ? t('insights.runs.selectionFull') : undefined}
                    onCheckedChange={(value) => toggle(job.id, value)}
                    aria-label={t('insights.runs.selectRun', { name: job.name })}
                  />
                  <div className="min-w-0 flex-1">
                    <p className="truncate text-sm text-ink">{job.name}</p>
                    <p className="truncate font-mono text-2xs text-ink-faint">{job.template_key}</p>
                  </div>
                  <PrimaryMetricValue
                    metric={job.primary_metric}
                    className="hidden sm:inline-flex"
                  />
                  <span className="whitespace-nowrap text-2xs text-ink-faint">
                    {formatRelative(job.created_at)}
                  </span>
                </li>
              )
            })}
          </ul>
        </>
      )}
    </Panel>
  )
}
