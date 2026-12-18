import { useEffect, useMemo, useState } from 'react'
import { useNavigate } from 'react-router-dom'
import { ShortcutsDialog } from '@/components/domain/ShortcutsDialog'
import { SHORTCUTS_OPEN_EVENT, createSequenceMatcher, isTypingTarget } from '@/lib/shortcuts'

/**
 * Global keyboard listener: "?" shortcuts dialog, "g" + letter navigation.
 *
 * It does not act in text fields, with modifier keys or while a dialog is
 * open; otherwise typing "g" into the search box would change the page.
 */
export function KeyboardShortcuts() {
  const navigate = useNavigate()
  const [open, setOpen] = useState(false)
  const matcher = useMemo(() => createSequenceMatcher(), [])

  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      if (event.defaultPrevented || event.metaKey || event.ctrlKey || event.altKey) return
      if (isTypingTarget(event.target)) return
      // If another modal (palette, confirm dialog) is open, no navigation happens.
      if (document.querySelector('[role="dialog"][aria-modal="true"]')) {
        matcher.reset()
        return
      }
      if (event.key === '?') {
        event.preventDefault()
        matcher.reset()
        setOpen(true)
        return
      }
      if (event.shiftKey || event.key.length !== 1) return
      const result = matcher.handle(event.key, Date.now())
      if (result && result !== 'pending') {
        event.preventDefault()
        navigate(result.to)
      }
    }
    const onOpen = () => setOpen(true)
    window.addEventListener('keydown', onKey)
    window.addEventListener(SHORTCUTS_OPEN_EVENT, onOpen)
    return () => {
      window.removeEventListener('keydown', onKey)
      window.removeEventListener(SHORTCUTS_OPEN_EVENT, onOpen)
    }
  }, [matcher, navigate])

  return <ShortcutsDialog open={open} onClose={() => setOpen(false)} />
}
