import type { ReactNode } from 'react'
import { useTranslation } from 'react-i18next'
import { Panel } from '@/components/ui'
import { cn } from '@/lib/utils'

/**
 * "Next step" strip: what can be done after a finished job.
 *
 * There was no way from a finished run to a version, an evaluation or a
 * comparison; the user had to search the menu. The strip only provides the
 * LAYOUT; the page decides which actions to show, based on the job's state.
 * Rule: at most one primary action.
 */
export function NextStepsStrip({
  children,
  hint,
  className,
}: {
  children: ReactNode
  hint?: ReactNode
  className?: string
}) {
  const { t } = useTranslation()
  return (
    <Panel
      className={cn('flex flex-wrap items-center gap-2 px-4 py-3', className)}
      aria-label={t('flows.nextSteps.title')}
      data-testid="next-steps"
    >
      <span className="label-caps mr-1">{t('flows.nextSteps.title')}</span>
      {children}
      {hint && <span className="basis-full text-2xs text-ink-faint sm:basis-auto">{hint}</span>}
    </Panel>
  )
}
