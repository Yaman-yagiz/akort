import { CheckCircle2, GitCompare, Plus } from 'lucide-react'
import { useTranslation } from 'react-i18next'
import { Link } from 'react-router-dom'
import { Button, Panel, PanelHeader, Progress } from '@/components/ui'
import type { Roadmap, RoadmapStep } from '@/lib/roadmap'
import { cn } from '@/lib/utils'

function StepMarker({ step, index }: { step: RoadmapStep; index: number }) {
  if (step.state === 'done') {
    return <CheckCircle2 className="mt-0.5 h-5 w-5 shrink-0 text-ok" aria-hidden />
  }
  return (
    <span
      aria-hidden
      className={cn(
        'mt-0.5 grid h-5 w-5 shrink-0 place-items-center rounded-full border font-mono text-2xs',
        step.state === 'current'
          ? 'border-signal bg-signal/10 text-signal ring-2 ring-signal/20'
          : 'border-line-strong text-ink-faint',
      )}
    >
      {index + 1}
    </span>
  )
}

function useStepText(step: RoadmapStep, projectName: string | null) {
  const { t } = useTranslation()
  const base = `insights.roadmap.steps.${step.key}`
  const title = t(`${base}.title` as never)
  let detail: string
  let cta: string = t(`${base}.cta` as never)
  if (step.state === 'done') {
    detail =
      step.key === 'project'
        ? t('insights.roadmap.steps.project.done', { name: projectName ?? '—' })
        : String(t(`${base}.done` as never, { count: step.count } as never))
  } else if (step.state === 'locked') {
    detail = t(`${base}.locked` as never)
  } else if (step.variant === 'pendingValidation') {
    detail = t('insights.roadmap.steps.data.pendingValidation')
    cta = t('insights.roadmap.steps.data.ctaValidation')
  } else if (step.variant === 'noVersion') {
    detail = t('insights.roadmap.steps.export.noVersion')
    cta = t('insights.roadmap.steps.export.ctaNoVersion')
  } else {
    detail = t(`${base}.todo` as never)
  }
  return { title, detail, cta }
}

function StepRow({
  step,
  index,
  projectName,
  canAct,
}: {
  step: RoadmapStep
  index: number
  projectName: string | null
  canAct: boolean
}) {
  const { t } = useTranslation()
  const { title, detail, cta } = useStepText(step, projectName)
  return (
    <li
      className={cn(
        'flex flex-wrap items-start gap-x-3 gap-y-2 px-4 py-3 sm:flex-nowrap',
        step.state === 'current' && 'bg-signal/5',
      )}
      aria-current={step.state === 'current' ? 'step' : undefined}
      data-step={step.key}
      data-state={step.state}
    >
      <StepMarker step={step} index={index} />
      <div className="min-w-0 flex-1">
        <p
          className={cn(
            'text-sm font-medium',
            step.state === 'locked' ? 'text-ink-muted' : 'text-ink',
          )}
        >
          {title}
          <span className="sr-only"> · {t(`insights.roadmap.states.${step.state}`)}</span>
        </p>
        <p className="mt-0.5 text-xs text-ink-muted">{detail}</p>
      </div>
      {step.state === 'current' && canAct && (
        <Link to={step.href} className="shrink-0 max-sm:ml-8 max-sm:basis-full">
          <Button size="sm" variant="primary">
            {cta}
          </Button>
        </Link>
      )}
    </li>
  )
}

/**
 * "Ilk modelinize 5 adim" (5 steps to your first model) card (Dashboard, R1).
 *
 * Steps are computed from real records (`lib/roadmap.ts`); the first missing step
 * carries the single primary action. Can be hidden per project. When all five
 * steps are done, the card shrinks to a one-line "continue" strip.
 */
export function RoadmapCard({
  roadmap,
  projectName,
  canAct,
  onHide,
}: {
  roadmap: Roadmap
  projectName: string | null
  canAct: boolean
  /** Without a project there is nowhere to store the hide preference; no button is drawn. */
  onHide?: () => void
}) {
  const { t } = useTranslation()
  const hide = onHide && (
    <Button size="sm" variant="ghost" onClick={onHide}>
      {t('insights.roadmap.hide')}
    </Button>
  )

  if (roadmap.complete) {
    return (
      <Panel className="flex flex-wrap items-center gap-3 px-4 py-3">
        <CheckCircle2 className="h-5 w-5 shrink-0 text-ok" aria-hidden />
        <div className="min-w-0 flex-1">
          <p className="text-sm font-medium text-ink">{t('insights.roadmap.completeTitle')}</p>
          <p className="text-xs text-ink-muted">{t('insights.roadmap.completeBody')}</p>
        </div>
        <div className="flex flex-wrap items-center gap-2">
          {canAct && (
            <Link to="/app/runs/new">
              <Button size="sm" variant="secondary">
                <Plus className="h-3.5 w-3.5" />
                {t('training.newRun')}
              </Button>
            </Link>
          )}
          <Link to="/app/runs/compare">
            <Button size="sm" variant="ghost">
              <GitCompare className="h-3.5 w-3.5" />
              {t('insights.nav.compare')}
            </Button>
          </Link>
          {hide}
        </div>
      </Panel>
    )
  }

  return (
    <Panel aria-label={t('insights.roadmap.title')}>
      <PanelHeader
        title={t('insights.roadmap.title')}
        description={t('insights.roadmap.progress', { done: roadmap.done })}
        actions={hide}
      />
      <div className="px-4 pt-3">
        <Progress value={roadmap.done} max={roadmap.steps.length} tone="ok" />
      </div>
      <ol className="mt-1 divide-y divide-line/60">
        {roadmap.steps.map((step, index) => (
          <StepRow
            key={step.key}
            step={step}
            index={index}
            projectName={projectName}
            canAct={canAct}
          />
        ))}
      </ol>
    </Panel>
  )
}
