import { Languages } from 'lucide-react'
import { useTranslation } from 'react-i18next'
import { SUPPORTED_LANGUAGES, changeLanguage, type LanguageCode } from '@/i18n'
import { cn } from '@/lib/utils'

interface LanguageSwitcherProps {
  /** In the narrow sidebar only the icon is shown. */
  compact?: boolean
  className?: string
}

/**
 * Language switcher. The choice is written to `localStorage`; it is not sent to the
 * server and stays in the browser as a per-user preference.
 */
export function LanguageSwitcher({ compact = false, className }: LanguageSwitcherProps) {
  const { t, i18n } = useTranslation()
  const active = i18n.resolvedLanguage ?? i18n.language

  if (compact) {
    const next =
      SUPPORTED_LANGUAGES[
        (SUPPORTED_LANGUAGES.findIndex((language) => language.code === active) + 1) %
          SUPPORTED_LANGUAGES.length
      ]
    return (
      <button
        type="button"
        onClick={() => changeLanguage(next.code)}
        aria-label={`${t('settings.language')}: ${next.label}`}
        title={next.label}
        className={cn(
          'inline-flex h-8 w-8 items-center justify-center rounded-panel text-ink-muted',
          'transition-colors hover:bg-surface-sunken hover:text-ink',
          className,
        )}
      >
        <span className="text-2xs font-semibold uppercase">{active}</span>
      </button>
    )
  }

  return (
    <div
      className={cn('inline-flex items-center gap-1', className)}
      role="group"
      aria-label={t('settings.language')}
    >
      <Languages className="mr-1 h-3.5 w-3.5 text-ink-faint" aria-hidden />
      {SUPPORTED_LANGUAGES.map((language) => {
        const selected = language.code === active
        return (
          <button
            key={language.code}
            type="button"
            lang={language.htmlLang}
            aria-pressed={selected}
            onClick={() => changeLanguage(language.code as LanguageCode)}
            className={cn(
              'rounded-panel px-2.5 py-1 text-xs transition-colors',
              selected
                ? 'bg-signal/12 font-medium text-signal ring-1 ring-signal/30'
                : 'text-ink-muted hover:bg-surface-sunken hover:text-ink',
            )}
          >
            {language.label}
          </button>
        )
      })}
    </div>
  )
}
