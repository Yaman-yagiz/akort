import {
  Activity,
  BookOpen,
  Boxes,
  CornerDownLeft,
  GitCompare,
  Keyboard,
  KeyRound,
  Zap,
  Database,
  FolderKanban,
  Languages,
  MessageSquareText,
  Moon,
  Plus,
  Rows3,
  Search,
  Sun,
} from 'lucide-react'
import { useCallback, useEffect, useMemo, useRef, useState, type ComponentType } from 'react'
import { useTranslation } from 'react-i18next'
import { useNavigate } from 'react-router-dom'
import { SUPPORTED_LANGUAGES, changeLanguage } from '@/i18n'
import { useDatasets, useJobs, useProjects } from '@/hooks/queries'
import {
  COMMAND_PALETTE_OPEN_EVENT,
  commandModifierLabel,
  openCommandPalette,
} from '@/lib/commandPalette'
import { KeySequence } from '@/components/domain/ShortcutsDialog'
import { usePaletteContextStore } from '@/lib/paletteContext'
import { openShortcuts, shortcutFor } from '@/lib/shortcuts'
import { cn } from '@/lib/utils'
import { useAuthStore } from '@/store/auth'
import { useUiStore } from '@/store/ui'

interface Command {
  id: string
  label: string
  hint?: string
  /** Keyboard shortcut (e.g. ["g", "r"]); shown as a hint on the row. */
  keys?: string[]
  group: string
  icon?: ComponentType<{ className?: string }>
  run: () => void
}

/** Search goes to the server only after this length. */
const MIN_QUERY = 2
/** The server search runs after typing has paused this long. */
export const SEARCH_DEBOUNCE_MS = 250

function useDebouncedValue<T>(value: T, delayMs: number): T {
  const [debounced, setDebounced] = useState(value)
  useEffect(() => {
    const id = window.setTimeout(() => setDebounced(value), delayMs)
    return () => window.clearTimeout(id)
  }, [value, delayMs])
  return debounced
}

/**
 * Global search field in the top bar.
 *
 * It used to sit in the sidebar; there it looked like a navigation item and
 * vanished completely in the collapsed sidebar. A search reachable from
 * anywhere in the app sits at the top centre of the screen.
 */
export function GlobalSearchTrigger({ className }: { className?: string }) {
  const { t } = useTranslation()
  return (
    <button
      type="button"
      onClick={openCommandPalette}
      aria-keyshortcuts="Meta+K Control+K"
      className={cn(
        'group flex h-9 w-full items-center gap-2 rounded-full border border-line bg-surface-sunken px-3.5',
        'text-xs text-ink-faint transition-all duration-150',
        'hover:border-line-strong hover:bg-surface-raised hover:text-ink-muted',
        'focus-visible:outline-hidden focus-visible:ring-2 focus-visible:ring-signal/40',
        className,
      )}
    >
      <Search
        className="h-3.5 w-3.5 shrink-0 transition-colors group-hover:text-signal"
        aria-hidden
      />
      <span className="flex-1 truncate text-left">{t('palette.placeholder')}</span>
      <kbd className="hidden shrink-0 rounded-sm border border-line bg-surface px-1.5 py-0.5 font-sans text-2xs text-ink-faint sm:block">
        {commandModifierLabel()}K
      </kbd>
    </button>
  )
}

/**
 * Command palette (Cmd/Ctrl + K).
 *
 * There are 14 menus and 24 routes; moving the mouse to the menu to navigate
 * between them is slow. The palette searches both pages and the USER'S OWN
 * records (projects, datasets, trainings) and goes straight there.
 *
 * Accessibility: combobox/listbox semantics, arrow-key navigation,
 * announcing the selected item via `aria-activedescendant`, closing with
 * Escape and focus moving to the search on open.
 */
export function CommandPalette() {
  const { t, i18n } = useTranslation()
  const navigate = useNavigate()
  const [open, setOpen] = useState(false)
  const [query, setQuery] = useState('')
  const [active, setActive] = useState(0)
  const inputRef = useRef<HTMLInputElement>(null)
  const listRef = useRef<HTMLUListElement>(null)

  // Commands by permission (RBAC): the audit log needs `audit:read`, creating needs
  // that action's permission in the active project.
  const isAdmin = useAuthStore((state) => state.can('audit:read', null))
  const projectId = useUiStore((state) => state.activeProjectId)
  const canTrain = useAuthStore((state) => state.can('training:run', projectId))
  const canAddData = useAuthStore((state) => state.can('dataset:write', projectId))
  const theme = useUiStore((state) => state.theme)
  const toggleTheme = useUiStore((state) => state.toggleTheme)
  const contextOwners = usePaletteContextStore((state) => state.owners)
  const density = useUiStore((state) => state.density)
  const setDensity = useUiStore((state) => state.setDensity)

  // Cmd/Ctrl+K opens it from anywhere; it works in form fields too because
  // the user's intent is clear (pressed together with a modifier key).
  useEffect(() => {
    const handler = (event: KeyboardEvent) => {
      if (event.key.toLowerCase() === 'k' && (event.metaKey || event.ctrlKey)) {
        event.preventDefault()
        setOpen((current) => !current)
      }
    }
    const openHandler = () => setOpen(true)
    window.addEventListener('keydown', handler)
    window.addEventListener(COMMAND_PALETTE_OPEN_EVENT, openHandler)
    return () => {
      window.removeEventListener('keydown', handler)
      window.removeEventListener(COMMAND_PALETTE_OPEN_EVENT, openHandler)
    }
  }, [])

  useEffect(() => {
    if (!open) return
    setQuery('')
    setActive(0)
    // Focus goes to the palette's own search field.
    const id = window.setTimeout(() => inputRef.current?.focus(), 0)
    document.body.style.overflow = 'hidden'
    return () => {
      window.clearTimeout(id)
      document.body.style.overflow = ''
    }
  }, [open])

  const term = query.trim()
  const searching = term.length >= MIN_QUERY
  // The server search runs when typing stops: every key meant 3 ILIKE queries.
  const serverTerm = useDebouncedValue(term, SEARCH_DEBOUNCE_MS)
  // While the palette is closed or the query is short, NO request is sent. It used
  // to send `limit: 0` in this state; the server returned 422 and since the palette
  // sat invisible on every page, every page load produced 3 x 422.
  const remote = open && searching && serverTerm.length >= MIN_QUERY
  const { data: projects } = useProjects({ search: serverTerm, limit: 5 }, { enabled: remote })
  const { data: datasets } = useDatasets(
    { search: serverTerm, limit: 5, project_id: projectId ?? undefined },
    { enabled: remote },
  )
  const { data: jobs } = useJobs(
    { search: serverTerm, limit: 5, project_id: projectId ?? undefined },
    { enabled: remote },
  )

  const go = useCallback(
    (to: string) => () => {
      setOpen(false)
      navigate(to)
    },
    [navigate],
  )

  const commands = useMemo<Command[]>(() => {
    const nav: Array<[string, string, ComponentType<{ className?: string }>]> = [
      ['/app', 'nav.dashboard', Activity],
      ['/app/projects', 'nav.projects', FolderKanban],
      ['/app/datasets', 'nav.datasets', Database],
      ['/app/labeling', 'nav.labeling', Database],
      ['/app/runs', 'nav.runs', Activity],
      ['/app/sweeps', 'nav.sweeps', Activity],
      ['/app/evaluations', 'nav.evaluations', Activity],
      ['/app/rag', 'nav.rag', Search],
      ['/app/models', 'nav.models', Boxes],
      ['/app/registry', 'nav.registry', Boxes],
      ['/app/inference', 'nav.inference', MessageSquareText],
      ['/app/approvals', 'nav.approvals', Boxes],
      ['/app/exports', 'nav.exports', Boxes],
      ['/app/hardware', 'nav.hardware', Activity],
      ['/app/infrastructure', 'nav.infrastructure', Activity],
      ['/app/settings', 'nav.settings', Activity],
      ['/app/docs', 'nav.docs', BookOpen],
    ]
    if (isAdmin) nav.push(['/app/audit', 'nav.audit', Activity])

    // Actions for the current page: at the top, because the user usually wants to
    // do something about what they are looking at.
    const context: Command[] = Object.values(contextOwners)
      .flat()
      .map((command) => ({
        id: `context:${command.id}`,
        label: command.label,
        hint: command.hint,
        group: t('palette.context'),
        icon: Zap,
        run: () => {
          setOpen(false)
          command.run()
        },
      }))

    const actions: Command[] = [
      {
        id: 'action:compare-runs',
        label: t('palette.compareRuns'),
        keys: shortcutFor('/app/runs/compare'),
        group: t('palette.actions'),
        icon: GitCompare,
        run: go('/app/runs/compare'),
      },
      {
        id: 'action:shortcuts',
        label: t('insights.shortcuts.open'),
        keys: ['?'],
        group: t('palette.actions'),
        icon: Keyboard,
        run: () => {
          setOpen(false)
          openShortcuts()
        },
      },
      {
        id: 'action:api-token',
        label: t('enterprise.tokens.create'),
        hint: t('nav.settings'),
        group: t('palette.actions'),
        icon: KeyRound,
        run: go('/app/settings'),
      },
    ]
    if (canTrain) {
      actions.push({
        id: 'action:new-training',
        label: t('training.newRun'),
        keys: shortcutFor('/app/runs/new'),
        group: t('palette.actions'),
        icon: Plus,
        run: go('/app/runs/new'),
      })
    }
    if (canAddData) {
      actions.push({
        id: 'action:new-dataset',
        label: t('datasets.create'),
        group: t('palette.actions'),
        icon: Plus,
        run: go('/app/datasets/new'),
      })
    }
    actions.push(
      {
        id: 'action:theme',
        label: theme === 'dark' ? t('app.theme.light') : t('app.theme.dark'),
        group: t('palette.actions'),
        icon: theme === 'dark' ? Sun : Moon,
        run: () => {
          toggleTheme()
          setOpen(false)
        },
      },
      {
        id: 'action:density',
        label: t('palette.toggleDensity'),
        hint:
          density === 'compact'
            ? t('settings.densityOptions.comfortable')
            : t('settings.densityOptions.compact'),
        group: t('palette.actions'),
        icon: Rows3,
        run: () => {
          setDensity(density === 'compact' ? 'comfortable' : 'compact')
          setOpen(false)
        },
      },
      {
        id: 'action:language',
        label: t('settings.language'),
        hint: SUPPORTED_LANGUAGES.map((language) => language.label).join(' / '),
        group: t('palette.actions'),
        icon: Languages,
        run: () => {
          const index = SUPPORTED_LANGUAGES.findIndex(
            (language) => language.code === (i18n.resolvedLanguage ?? i18n.language),
          )
          changeLanguage(SUPPORTED_LANGUAGES[(index + 1) % SUPPORTED_LANGUAGES.length].code)
          setOpen(false)
        },
      },
    )

    const pages: Command[] = nav.map(([to, key, icon]) => ({
      id: `nav:${to}`,
      label: t(key as never),
      keys: shortcutFor(to),
      group: t('palette.pages'),
      icon,
      run: go(to),
    }))

    // For a short query, the cached result of the previous search is not shown.
    const records: Command[] = [
      ...((remote && projects?.items) || []).map((item) => ({
        id: `project:${item.id}`,
        label: item.name,
        hint: t('nav.projects'),
        group: t('palette.records'),
        icon: FolderKanban,
        run: go('/app/projects'),
      })),
      ...((remote && datasets?.items) || []).map((item) => ({
        id: `dataset:${item.id}`,
        label: item.name,
        hint: item.dataset_format,
        group: t('palette.records'),
        icon: Database,
        run: go(`/app/datasets/${item.id}`),
      })),
      ...((remote && jobs?.items) || []).map((item) => ({
        id: `job:${item.id}`,
        label: item.name,
        hint: item.template_key,
        group: t('palette.records'),
        icon: Activity,
        run: go(`/app/runs/${item.id}`),
      })),
    ]

    const needle = term.toLocaleLowerCase()
    const matches = (command: Command) =>
      !needle ||
      command.label.toLocaleLowerCase().includes(needle) ||
      (command.hint ?? '').toLocaleLowerCase().includes(needle)

    // Records first: when users search, they are usually looking for their own data.
    return [
      ...context.filter(matches),
      ...records,
      ...actions.filter(matches),
      ...pages.filter(matches),
    ]
  }, [
    canAddData,
    canTrain,
    contextOwners,
    datasets,
    density,
    go,
    i18n,
    isAdmin,
    jobs,
    projects,
    remote,
    setDensity,
    t,
    term,
    theme,
    toggleTheme,
  ])

  useEffect(() => setActive(0), [term, commands.length])

  const onKeyDown = (event: React.KeyboardEvent) => {
    if (event.key === 'Escape') {
      event.preventDefault()
      setOpen(false)
      return
    }
    if (event.key === 'ArrowDown' || event.key === 'ArrowUp') {
      event.preventDefault()
      if (commands.length === 0) return
      const step = event.key === 'ArrowDown' ? 1 : -1
      const next = (active + step + commands.length) % commands.length
      setActive(next)
      // `?.()`: in environments like jsdom `scrollIntoView` is not defined and
      // would throw on every arrow key press.
      const node = listRef.current?.querySelector(`[data-index="${next}"]`)
      node?.scrollIntoView?.({ block: 'nearest' })
      return
    }
    if (event.key === 'Enter') {
      event.preventDefault()
      commands[active]?.run()
    }
  }

  if (!open) return null

  let lastGroup = ''

  return (
    <div className="fixed inset-0 z-50 flex items-start justify-center p-4 pt-[10vh]">
      <div
        className="fixed inset-0 bg-black/60 backdrop-blur-xs"
        onClick={() => setOpen(false)}
        aria-hidden
      />
      <div
        role="dialog"
        aria-modal="true"
        aria-label={t('palette.title')}
        className="relative z-10 w-full max-w-xl animate-fade-in overflow-hidden rounded-card border border-line bg-surface shadow-pop"
      >
        <div className="flex items-center gap-2 border-b border-line px-3">
          <Search className="h-4 w-4 shrink-0 text-ink-faint" aria-hidden />
          <input
            ref={inputRef}
            value={query}
            onChange={(event) => setQuery(event.target.value)}
            onKeyDown={onKeyDown}
            placeholder={t('palette.placeholder')}
            aria-label={t('palette.title')}
            role="combobox"
            aria-expanded
            aria-controls="command-palette-list"
            aria-activedescendant={commands[active] ? `cmd-${commands[active].id}` : undefined}
            // The global `:focus-visible` rule draws a ring in the signal
            // colour. Not needed here: the palette is already a modal dialog
            // and focus goes straight to this field on open - where the
            // focus is is not unclear. The ring made the search field look
            // like a box inside a box. The selection in the list is
            // highlighted separately; buttons reached with Tab keep their ring.
            className="h-12 w-full bg-transparent text-sm text-ink outline-hidden placeholder:text-ink-faint focus-visible:ring-0 focus-visible:ring-offset-0"
          />
          <kbd className="hidden shrink-0 rounded-sm border border-line px-1.5 py-0.5 text-2xs text-ink-faint sm:block">
            Esc
          </kbd>
        </div>

        <ul
          id="command-palette-list"
          ref={listRef}
          role="listbox"
          aria-label={t('palette.title')}
          className="max-h-[50vh] overflow-y-auto p-1.5"
        >
          {commands.length === 0 && (
            <li className="px-3 py-6 text-center text-xs text-ink-faint">{t('app.empty')}</li>
          )}
          {commands.map((command, index) => {
            const Icon = command.icon
            const newGroup = command.group !== lastGroup
            lastGroup = command.group
            return (
              <li key={command.id}>
                {newGroup && <p className="label-caps px-2.5 pb-1 pt-2">{command.group}</p>}
                <button
                  type="button"
                  id={`cmd-${command.id}`}
                  data-index={index}
                  role="option"
                  aria-selected={index === active}
                  onMouseEnter={() => setActive(index)}
                  onClick={command.run}
                  className={cn(
                    'flex w-full items-center gap-2.5 rounded-panel px-2.5 py-2 text-left text-sm transition-colors',
                    index === active ? 'bg-signal/12 text-ink' : 'text-ink-muted hover:text-ink',
                  )}
                >
                  {Icon && <Icon className="h-3.5 w-3.5 shrink-0 text-ink-faint" />}
                  <span className="min-w-0 flex-1 truncate">{command.label}</span>
                  {command.hint && (
                    <span className="shrink-0 font-mono text-2xs text-ink-faint">
                      {command.hint}
                    </span>
                  )}
                  {command.keys && (
                    <>
                      <span className="sr-only">{command.keys.join(' ')}</span>
                      <KeySequence keys={command.keys} className="hidden shrink-0 sm:inline-flex" />
                    </>
                  )}
                  {index === active && (
                    <CornerDownLeft className="h-3 w-3 shrink-0 text-ink-faint" aria-hidden />
                  )}
                </button>
              </li>
            )
          })}
        </ul>
      </div>
    </div>
  )
}
