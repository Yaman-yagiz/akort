import { CheckCircle2 } from 'lucide-react'
import { useRef, type KeyboardEvent } from 'react'
import { useTranslation } from 'react-i18next'
import { Link } from 'react-router-dom'
import { Badge } from '@/components/ui'
import { groupTemplates, type FormTemplate } from '@/lib/trainingForm'
import { cn } from '@/lib/utils'
import { useAuthStore } from '@/store/auth'
import { templateName } from '@/lib/templateName'

/**
 * Task cards: the 12 templates sat in a dropdown without descriptions.
 * Cards are grouped by modality; each card carries a one-line "what it is for"
 * description and the number of compatible datasets in this project.
 *
 * Accessibility: a single `radiogroup`; arrow keys move the selection between
 * cards, only the selected card is in the tab order (roving tabindex).
 */
export function TemplatePicker({
  templates,
  value,
  onChange,
  compatibleCount,
}: {
  templates: FormTemplate[]
  value: string
  onChange: (key: string) => void
  compatibleCount: (template: FormTemplate) => number
}) {
  const { t, i18n } = useTranslation()
  const canAddData = useAuthStore((state) => state.can('dataset:write'))
  const refs = useRef(new Map<string, HTMLButtonElement>())
  const groups = groupTemplates(templates)
  const ordered = groups.flatMap(([, items]) => items)

  function move(event: KeyboardEvent<HTMLButtonElement>, key: string) {
    const index = ordered.findIndex((item) => item.key === key)
    let next: number | null = null
    if (event.key === 'ArrowRight' || event.key === 'ArrowDown') next = index + 1
    if (event.key === 'ArrowLeft' || event.key === 'ArrowUp') next = index - 1
    if (event.key === 'Home') next = 0
    if (event.key === 'End') next = ordered.length - 1
    if (next === null) return
    event.preventDefault()
    const target = ordered[(next + ordered.length) % ordered.length]
    if (!target) return
    onChange(target.key)
    refs.current.get(target.key)?.focus()
  }

  function hint(template: FormTemplate): string {
    const key = `trainingForm.templateHints.${template.key}`
    return i18n.exists(key) ? t(key as never) : template.description
  }

  return (
    <div role="radiogroup" aria-label={t('trainingForm.taskTitle')} className="space-y-4">
      {groups.map(([group, items]) => (
        <section key={group} aria-label={t(`trainingForm.groups.${group}`)}>
          <p className="label-caps mb-2">{t(`trainingForm.groups.${group}`)}</p>
          <div className="grid gap-2 sm:grid-cols-2 xl:grid-cols-3">
            {items.map((template) => {
              const selected = template.key === value
              const count = compatibleCount(template)
              const needsData = template.accepted_formats.length > 0
              return (
                <button
                  key={template.key}
                  ref={(node) => {
                    if (node) refs.current.set(template.key, node)
                    else refs.current.delete(template.key)
                  }}
                  type="button"
                  role="radio"
                  aria-checked={selected}
                  tabIndex={selected ? 0 : -1}
                  onClick={() => onChange(template.key)}
                  onKeyDown={(event) => move(event, template.key)}
                  className={cn(
                    'flex h-full flex-col gap-1.5 rounded-panel border px-3 py-2.5 text-left transition-colors',
                    'focus-visible:outline-hidden focus-visible:ring-2 focus-visible:ring-signal/40',
                    selected
                      ? 'border-signal bg-signal/10'
                      : 'border-line bg-surface-sunken hover:border-line-strong',
                  )}
                >
                  <span className="flex items-start justify-between gap-2">
                    <span className="text-xs font-semibold text-ink">{templateName(template)}</span>
                    {selected && (
                      <CheckCircle2 className="h-3.5 w-3.5 shrink-0 text-signal" aria-hidden />
                    )}
                  </span>
                  <span className="text-2xs leading-relaxed text-ink-muted">{hint(template)}</span>
                  {needsData && (
                    <span className="mt-auto flex flex-wrap items-center gap-1 pt-0.5">
                      <Badge tone={count > 0 ? 'ok' : 'neutral'}>
                        {count > 0
                          ? t('trainingForm.compatibleCount', { count })
                          : t('trainingForm.noCompatible')}
                      </Badge>
                      <code className="font-mono text-2xs text-ink-faint">
                        {template.accepted_formats.join(' · ')}
                      </code>
                    </span>
                  )}
                </button>
              )
            })}
          </div>
        </section>
      ))}
      {canAddData && (
        <p className="text-2xs text-ink-faint">
          {t('trainingForm.needData')}{' '}
          <Link to="/app/datasets/new" className="text-signal underline-offset-2 hover:underline">
            {t('trainingForm.createDataset')}
          </Link>
        </p>
      )}
    </div>
  )
}
