import type { ReactNode } from 'react'
import { useTranslation } from 'react-i18next'
import { Panel } from '@/components/ui'
import { cn } from '@/lib/utils'

/**
 * "Sonraki adim" seridi: bitmis bir isin ardindan yapilabilecekler.
 *
 * Tamamlanan kosudan versiyona, degerlendirmeye, karsilastirmaya gecis
 * yoktu; kullanici menude aramak zorundaydi. Serit yalnizca DUZENI verir;
 * hangi eylemlerin gosterilecegine sayfa, isin durumuna gore karar verir.
 * Kural: en fazla bir birincil eylem.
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
