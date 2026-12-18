/**
 * Keyboard shortcuts: the SINGLE source.
 *
 * The same table is shown both in the `?` window and as hints in the command
 * palette, and the global listener also works from it; three separate lists
 * would drift apart unaware of each other.
 *
 * Navigation is "g" + letter (the Linear/GitHub pattern): first `g`, then a
 * letter shortly after. Single-key navigation fired by accident while typing.
 */

export interface NavShortcut {
  keys: [string, string]
  to: string
  labelKey: string
}

export const NAV_SHORTCUTS: NavShortcut[] = [
  { keys: ['g', 'd'], to: '/app', labelKey: 'nav.dashboard' },
  { keys: ['g', 'v'], to: '/app/datasets', labelKey: 'nav.datasets' },
  { keys: ['g', 'l'], to: '/app/labeling', labelKey: 'nav.labeling' },
  { keys: ['g', 'r'], to: '/app/runs', labelKey: 'nav.runs' },
  { keys: ['g', 'n'], to: '/app/runs/new', labelKey: 'training.newRun' },
  { keys: ['g', 'w'], to: '/app/sweeps', labelKey: 'nav.sweeps' },
  { keys: ['g', 'c'], to: '/app/runs/compare', labelKey: 'insights.nav.compare' },
  { keys: ['g', 'e'], to: '/app/evaluations', labelKey: 'nav.evaluations' },
  { keys: ['g', 'q'], to: '/app/rag', labelKey: 'nav.rag' },
  { keys: ['g', 'm'], to: '/app/models', labelKey: 'nav.models' },
  { keys: ['g', 'x'], to: '/app/exports', labelKey: 'nav.exports' },
  { keys: ['g', 'a'], to: '/app/approvals', labelKey: 'nav.approvals' },
  { keys: ['g', 'p'], to: '/app/projects', labelKey: 'nav.projects' },
  { keys: ['g', 'h'], to: '/app/hardware', labelKey: 'nav.hardware' },
  { keys: ['g', 'i'], to: '/app/infrastructure', labelKey: 'nav.infrastructure' },
  { keys: ['g', 's'], to: '/app/settings', labelKey: 'nav.settings' },
]

/** A route's shortcut (for the palette hint). */
export function shortcutFor(to: string): string[] | undefined {
  return NAV_SHORTCUTS.find((item) => item.to === to)?.keys
}

/** Longest time to wait for the second key. */
export const SEQUENCE_TIMEOUT_MS = 1200

/**
 * Resolves a "g" + letter sequence. Pure function: the time is passed in, so
 * it can be tested.
 */
export function createSequenceMatcher(
  shortcuts: NavShortcut[] = NAV_SHORTCUTS,
  timeoutMs = SEQUENCE_TIMEOUT_MS,
) {
  let pending: { key: string; at: number } | null = null
  return {
    /** `pending`: first key received; `NavShortcut`: sequence complete; `null`: no match. */
    handle(key: string, now: number): NavShortcut | 'pending' | null {
      const lowered = key.toLowerCase()
      if (pending && now - pending.at <= timeoutMs) {
        const first = pending.key
        pending = null
        const hit = shortcuts.find((item) => item.keys[0] === first && item.keys[1] === lowered)
        if (hit) return hit
      }
      pending = null
      if (shortcuts.some((item) => item.keys[0] === lowered)) {
        pending = { key: lowered, at: now }
        return 'pending'
      }
      return null
    },
    reset() {
      pending = null
    },
  }
}

/**
 * Shortcuts do not fire while the user is typing in a field: the letter "g" in
 * a search box must not change the page.
 */
export function isTypingTarget(target: EventTarget | null): boolean {
  if (!target || typeof (target as HTMLElement).closest !== 'function') return false
  const element = target as HTMLElement
  if (element.isContentEditable) return true
  return Boolean(
    element.closest(
      'input, textarea, select, [contenteditable="true"], [role="combobox"], [role="listbox"], [role="dialog"] [role="option"]',
    ),
  )
}

/** To open the shortcuts window from anywhere in the app. */
export const SHORTCUTS_OPEN_EVENT = 'akort:open-shortcuts'

export function openShortcuts() {
  window.dispatchEvent(new CustomEvent(SHORTCUTS_OPEN_EVENT))
}
