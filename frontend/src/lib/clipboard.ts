/**
 * Copies text to the clipboard; returns `true` if it was copied.
 *
 * `navigator.clipboard` exists only in a secure context (HTTPS or localhost).
 * It is undefined in the UI opened from the office network via `http://<server>:8080`:
 * the copy buttons silently did nothing and even said "copied". In that case a
 * hidden text area and `document.execCommand('copy')` are used; it runs inside the
 * user gesture (click).
 *
 * The return value matters: "copied" is said ONLY if it was really copied;
 * otherwise the user is told to select and copy the text.
 */
export async function copyText(text: string): Promise<boolean> {
  if (typeof navigator !== 'undefined' && navigator.clipboard?.writeText) {
    try {
      await navigator.clipboard.writeText(text)
      return true
    } catch {
      // Permission denied or the document is not focused: fall back to the old way.
    }
  }
  return legacyCopy(text)
}

function legacyCopy(text: string): boolean {
  // eslint-disable-next-line @typescript-eslint/no-deprecated -- no navigator.clipboard on HTTP; standard fallback
  if (typeof document === 'undefined' || typeof document.execCommand !== 'function') return false
  // An open modal keeps focus inside itself; a field outside cannot be selected.
  // The field is added inside the dialog that holds focus.
  const active = document.activeElement
  const host =
    (active instanceof HTMLElement ? active.closest<HTMLElement>('[role="dialog"]') : null) ??
    document.body
  const area = document.createElement('textarea')
  area.value = text
  area.setAttribute('readonly', '')
  area.setAttribute('aria-hidden', 'true')
  area.tabIndex = -1
  Object.assign(area.style, {
    position: 'fixed',
    top: '0',
    left: '0',
    width: '1px',
    height: '1px',
    opacity: '0',
    pointerEvents: 'none',
  })
  const selection = document.getSelection()
  const previous = selection && selection.rangeCount > 0 ? selection.getRangeAt(0) : null
  host.appendChild(area)
  let copied: boolean
  try {
    area.focus({ preventScroll: true })
    area.select()
    area.setSelectionRange(0, text.length)
    // eslint-disable-next-line @typescript-eslint/no-deprecated -- no navigator.clipboard on HTTP; standard fallback
    copied = document.execCommand('copy')
  } catch {
    copied = false
  } finally {
    area.remove()
    if (active instanceof HTMLElement) active.focus({ preventScroll: true })
    if (previous && selection) {
      selection.removeAllRanges()
      selection.addRange(previous)
    }
  }
  return copied
}
