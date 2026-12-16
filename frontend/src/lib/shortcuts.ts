/**
 * Klavye kisayollari: TEK kaynak.
 *
 * Ayni tablo hem `?` penceresinde hem komut paletinde ipucu olarak
 * gosterilir ve global dinleyici de buradan calisir; uc ayri liste
 * birbirinden habersiz ayrisirdi.
 *
 * Gezinme "g" + harf (Linear/GitHub kalibi): once `g`, sonra kisa sure
 * icinde harf. Tek tuslu gezinme yazarken yanlislikla tetiklenirdi.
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

/** Bir rotanin kisayolu (palet ipucu icin). */
export function shortcutFor(to: string): string[] | undefined {
  return NAV_SHORTCUTS.find((item) => item.to === to)?.keys
}

/** Ikinci tus icin beklenen en uzun sure. */
export const SEQUENCE_TIMEOUT_MS = 1200

/**
 * "g" + harf dizisini cozer. Saf fonksiyon: zaman disaridan verilir, bu
 * yuzden test edilebilir.
 */
export function createSequenceMatcher(
  shortcuts: NavShortcut[] = NAV_SHORTCUTS,
  timeoutMs = SEQUENCE_TIMEOUT_MS,
) {
  let pending: { key: string; at: number } | null = null
  return {
    /** `pending`: ilk tus alindi; `NavShortcut`: dizi tamamlandi; `null`: eslesme yok. */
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
 * Kullanici bir alana yaziyorsa kisayol calismaz: "g" harfi bir arama
 * kutusunda sayfa degistirmemeli.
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

/** Kisayol penceresini uygulamanin herhangi bir yerinden acmak icin. */
export const SHORTCUTS_OPEN_EVENT = 'akort:open-shortcuts'

export function openShortcuts() {
  window.dispatchEvent(new CustomEvent(SHORTCUTS_OPEN_EVENT))
}
