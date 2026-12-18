import { useTranslation } from 'react-i18next'
import { Link } from 'react-router-dom'
import { cn } from '@/lib/utils'

/**
 * Models and Registry are two views of the same data: cards per model and a
 * table of all versions. The routes did not change; the menu has one entry
 * (Models), and this switch toggles between the two views.
 */
export function ModelsViewSwitch({ active }: { active: 'models' | 'versions' }) {
  const { t } = useTranslation()
  const options = [
    { key: 'models', to: '/app/models', label: t('insights.modelsView.byModel') },
    { key: 'versions', to: '/app/registry', label: t('insights.modelsView.allVersions') },
  ] as const
  return (
    <nav
      aria-label={t('insights.modelsView.label')}
      className="inline-flex rounded-panel border border-line bg-surface-sunken p-0.5"
    >
      {options.map((option) => {
        const current = option.key === active
        return (
          <Link
            key={option.key}
            to={option.to}
            aria-current={current ? 'page' : undefined}
            className={cn(
              'rounded-md px-3 py-1 text-xs font-medium transition-colors',
              'focus-visible:outline-hidden focus-visible:ring-2 focus-visible:ring-signal/30',
              current
                ? 'bg-surface-raised text-ink shadow-xs ring-1 ring-line'
                : 'text-ink-muted hover:text-ink',
            )}
          >
            {option.label}
          </Link>
        )
      })}
    </nav>
  )
}
