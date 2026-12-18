/**
 * Opens the command palette from anywhere in the app.
 *
 * Why an event: the palette's open/closed state belongs to its own component.
 * Moving it to a global store would make it persistent (it would open already
 * open after a page reload). Why a separate file: exporting a non-component
 * from a component file breaks React Fast Refresh.
 */
export const COMMAND_PALETTE_OPEN_EVENT = 'akort:open-command-palette'

export function openCommandPalette() {
  window.dispatchEvent(new CustomEvent(COMMAND_PALETTE_OPEN_EVENT))
}

/** The correct modifier key label for the user's operating system. */
export function commandModifierLabel() {
  if (typeof navigator === 'undefined') return 'Ctrl'
  // `navigator.platform` is deprecated. Chromium provides `userAgentData`;
  // in Firefox and Safari the user-agent text ("Macintosh", "iPhone") is enough.
  const hints = (navigator as Navigator & { userAgentData?: { platform?: string } }).userAgentData
  const platform = hints?.platform || navigator.userAgent
  return /mac|iphone|ipad/i.test(platform) ? '⌘' : 'Ctrl'
}
