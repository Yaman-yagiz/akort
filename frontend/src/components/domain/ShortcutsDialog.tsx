import { Search } from 'lucide-react'
import { useEffect, useMemo, useRef, useState } from 'react'
import { useTranslation } from 'react-i18next'
import { Dialog } from '@/components/ui'
import { commandModifierLabel } from '@/lib/commandPalette'
import { NAV_SHORTCUTS } from '@/lib/shortcuts'
import { cn } from '@/lib/utils'

/** Key badge: the palette and the dialog share the same look. */
export function Kbd({ children, className }: { children: React.ReactNode; className?: string }) {
  return (
    <kbd
      className={cn(
        'inline-flex min-w-5 items-center justify-center rounded-sm border border-line',
        'bg-surface-sunken px-1 py-px font-sans text-2xs font-medium uppercase text-ink-muted',
        className,
      )}
    >
      {children}
    </kbd>
  )
}

export function KeySequence({ keys, className }: { keys: string[]; className?: string }) {
  return (
    <span className={cn('inline-flex items-center gap-1', className)} aria-hidden>
      {keys.map((key, index) => (
        <Kbd key={`${key}-${index}`}>{key}</Kbd>
      ))}
    </span>
  )
}

interface Row {
  id: string
  group: string
  label: string
  keys: string[]
}

/**
 * Searchable shortcuts dialog opened with "?" (Linear pattern).
 *
 * Rows are generated from the `lib/shortcuts.ts` table; the palette and the global
 * listener use the same table.
 */
export function ShortcutsDialog({ open, onClose }: { open: boolean; onClose: () => void }) {
  const { t } = useTranslation()
  const [query, setQuery] = useState('')
  const inputRef = useRef<HTMLInputElement>(null)

  useEffect(() => {
    if (!open) return
    setQuery('')
    const id = window.setTimeout(() => inputRef.current?.focus(), 0)
    return () => window.clearTimeout(id)
  }, [open])

  const rows = useMemo<Row[]>(() => {
    const general = t('insights.shortcuts.groups.general')
    const navigation = t('insights.shortcuts.groups.navigation')
    const labeling = t('insights.shortcuts.groups.labeling')
    return [
      {
        id: 'palette',
        group: general,
        label: t('insights.shortcuts.palette'),
        keys: [commandModifierLabel(), 'K'],
      },
      { id: 'help', group: general, label: t('insights.shortcuts.help'), keys: ['?'] },
      { id: 'close', group: general, label: t('insights.shortcuts.close'), keys: ['Esc'] },
      ...NAV_SHORTCUTS.map((item) => ({
        id: `nav:${item.to}`,
        group: navigation,
        label: t('insights.shortcuts.goTo', { page: t(item.labelKey as never) }),
        keys: [...item.keys],
      })),
      {
        id: 'label-choose',
        group: labeling,
        label: t('insights.shortcuts.labelChoose'),
        keys: ['1', '…', '9'],
      },
      { id: 'label-save', group: labeling, label: t('insights.shortcuts.labelSave'), keys: ['↵'] },
      { id: 'label-skip', group: labeling, label: t('labeling.skip'), keys: ['S'] },
      {
        id: 'label-uncertain',
        group: labeling,
        label: t('labeling.markUncertain'),
        keys: ['U'],
      },
      {
        id: 'label-move',
        group: labeling,
        label: t('insights.shortcuts.labelMove'),
        keys: ['←', '→'],
      },
    ]
  }, [t])

  const needle = query.trim().toLocaleLowerCase()
  const visible = needle
    ? rows.filter(
        (row) =>
          row.label.toLocaleLowerCase().includes(needle) ||
          row.keys.join(' ').toLocaleLowerCase().includes(needle),
      )
    : rows

  const groups = visible.reduce<Array<{ name: string; rows: Row[] }>>((acc, row) => {
    const last = acc[acc.length - 1]
    if (last && last.name === row.group) last.rows.push(row)
    else acc.push({ name: row.group, rows: [row] })
    return acc
  }, [])

  return (
    <Dialog
      open={open}
      onClose={onClose}
      title={t('insights.shortcuts.title')}
      description={t('insights.shortcuts.subtitle')}
    >
      <div className="space-y-3">
        <div className="relative">
          <Search
            className="pointer-events-none absolute left-2.5 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-ink-faint"
            aria-hidden
          />
          <input
            ref={inputRef}
            value={query}
            onChange={(event) => setQuery(event.target.value)}
            placeholder={t('insights.shortcuts.search')}
            aria-label={t('insights.shortcuts.search')}
            className="h-9 w-full rounded-panel border border-line bg-surface-sunken pl-8 pr-3 text-sm text-ink placeholder:text-ink-faint focus:border-signal focus:outline-hidden"
          />
        </div>
        {visible.length === 0 ? (
          <p className="py-6 text-center text-xs text-ink-faint">{t('insights.shortcuts.empty')}</p>
        ) : (
          <div className="space-y-3">
            {groups.map((group) => (
              <section key={group.name}>
                <h3 className="label-caps pb-1">{group.name}</h3>
                <dl className="space-y-0.5">
                  {group.rows.map((row) => (
                    <div
                      key={row.id}
                      className="flex items-center justify-between gap-3 rounded-panel px-2 py-1.5 hover:bg-surface-raised"
                    >
                      <dt className="min-w-0 truncate text-xs text-ink">{row.label}</dt>
                      <dd className="shrink-0">
                        <span className="sr-only">{row.keys.join(' ')}</span>
                        <KeySequence keys={row.keys} />
                      </dd>
                    </div>
                  ))}
                </dl>
              </section>
            ))}
          </div>
        )}
      </div>
    </Dialog>
  )
}
