import { Check, Circle, Pause, X } from 'lucide-react'
import { Fragment } from 'react'
import { useTranslation } from 'react-i18next'
import type { JobStatus } from '@/lib/types'
import { RAIL_STAGES, stageStates, type StepState } from './lifecycle'
import { cn } from '@/lib/utils'

const STATE_CLASS: Record<StepState, string> = {
  complete: 'border-ok/40 bg-ok/10 text-ok',
  active: 'border-signal/50 bg-signal/10 text-signal',
  failed: 'border-danger/50 bg-danger/10 text-danger',
  stopped: 'border-warn/50 bg-warn/10 text-warn',
  pending: 'border-line bg-surface-sunken text-ink-faint',
}

function StepIcon({ state }: { state: StepState }) {
  if (state === 'complete') return <Check className="h-3 w-3" aria-hidden />
  if (state === 'failed') return <X className="h-3 w-3" aria-hidden />
  if (state === 'stopped') return <Pause className="h-3 w-3" aria-hidden />
  if (state === 'active')
    return <span className="h-2 w-2 animate-pulse-soft rounded-full bg-current" aria-hidden />
  return <Circle className="h-2.5 w-2.5" aria-hidden />
}

/**
 * Kosunun asama rayi (Vercel deployment adimlari gibi): kuyrukta -> model
 * yukleniyor -> tokenize -> egitiliyor -> degerlendiriliyor -> kaydediliyor
 * -> bitti. Veri hem `job.stage`'de hem SSE `stage` olayinda vardi ama
 * sayfada hic gosterilmiyordu.
 */
export function RunStageRail({
  stage,
  status,
  queuePosition,
  className,
}: {
  stage: string | null | undefined
  status: JobStatus
  queuePosition?: number | null
  className?: string
}) {
  const { t } = useTranslation()
  const states = stageStates(stage, status)

  return (
    <ol
      aria-label={t('flows.stageRail.label')}
      className={cn('flex flex-wrap items-center gap-x-1.5 gap-y-2', className)}
      data-testid="stage-rail"
    >
      {RAIL_STAGES.map((key, index) => {
        const state = states[index]
        return (
          <Fragment key={key}>
            {index > 0 && (
              <li
                aria-hidden
                className={cn(
                  'hidden h-px w-5 sm:block',
                  state === 'pending' ? 'bg-line' : 'bg-line-strong',
                )}
              />
            )}
            <li
              aria-current={state === 'active' ? 'step' : undefined}
              data-state={state}
              className={cn(
                'inline-flex items-center gap-1.5 rounded-full border px-2 py-0.5 text-2xs font-medium',
                STATE_CLASS[state],
              )}
            >
              <StepIcon state={state} />
              <span>{t(`training.stages.${key}`)}</span>
              {key === 'queued' && state === 'active' && queuePosition != null && (
                <span className="font-mono">#{queuePosition}</span>
              )}
              <span className="sr-only">({t(`flows.stageRail.state.${state}`)})</span>
            </li>
          </Fragment>
        )
      })}
    </ol>
  )
}
