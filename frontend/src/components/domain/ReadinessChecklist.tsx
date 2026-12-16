import { AlertTriangle, CheckCircle2, Circle, Info, Loader2, XCircle } from 'lucide-react'
import type { ReactNode } from 'react'
import { useTranslation } from 'react-i18next'
import { Link } from 'react-router-dom'
import { Button, Panel, PanelHeader } from '@/components/ui'
import { cn } from '@/lib/utils'
import { readinessScore, type ReadinessItem, type ReadinessState } from './lifecycle'

const ICONS: Record<ReadinessState, { icon: typeof Circle; cls: string }> = {
  ok: { icon: CheckCircle2, cls: 'text-ok' },
  todo: { icon: Circle, cls: 'text-ink-faint' },
  warn: { icon: AlertTriangle, cls: 'text-warn' },
  blocked: { icon: XCircle, cls: 'text-danger' },
  info: { icon: Info, cls: 'text-info' },
  loading: { icon: Loader2, cls: 'animate-spin text-ink-faint' },
}

/**
 * Yayina hazirlik kontrol listesi (R12).
 *
 * Terfi hazirligi eskiden ancak "Promote et" dugmesine basinca, bir
 * diyalogun icinde gorunuyordu. Liste sayfa acilir acilmaz ne eksik
 * oldugunu ve her eksigin hangi eylemle kapanacagini soyler.
 */
export function ReadinessChecklist({
  title,
  items,
  className,
}: {
  title: ReactNode
  items: ReadinessItem[]
  className?: string
}) {
  const { t } = useTranslation()
  const { passed, total } = readinessScore(items)
  return (
    <Panel className={className} data-testid="readiness">
      <PanelHeader title={title} description={t('flows.readiness.score', { passed, total })} />
      <ul className="divide-y divide-line">
        {items.map((item) => {
          const { icon: Icon, cls } = ICONS[item.state]
          return (
            <li
              key={item.key}
              data-state={item.state}
              className="flex flex-wrap items-start gap-x-3 gap-y-1 px-4 py-2.5"
            >
              <Icon className={cn('mt-0.5 h-4 w-4 shrink-0', cls)} aria-hidden />
              <div className="min-w-40 flex-1">
                <p className="text-xs text-ink">
                  {item.label}
                  <span className="sr-only"> ({t(`flows.readiness.state.${item.state}`)})</span>
                  {item.optional && (
                    <span className="ml-1.5 text-2xs text-ink-faint">
                      {t('flows.readiness.optional')}
                    </span>
                  )}
                </p>
                {item.detail && (
                  <p className="mt-0.5 wrap-break-word text-2xs text-ink-muted">{item.detail}</p>
                )}
              </div>
              {item.action &&
                (item.action.to ? (
                  <Link to={item.action.to}>
                    <Button size="sm" variant="ghost">
                      {item.action.label}
                    </Button>
                  </Link>
                ) : (
                  <Button size="sm" variant="ghost" onClick={item.action.onClick}>
                    {item.action.label}
                  </Button>
                ))}
            </li>
          )
        })}
      </ul>
    </Panel>
  )
}
