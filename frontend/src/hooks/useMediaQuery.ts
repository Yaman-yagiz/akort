import { useEffect, useState } from 'react'

/**
 * Binds a CSS media query to React state.
 *
 * Why JS: rendering the table both as a table and as cards and hiding one
 * with CSS doubles the DOM, and the same text appears twice on the page.
 * Rendering only one is both lighter and correct for accessibility
 * tools.
 *
 * In environments without `matchMedia` (old jsdom, server side) it returns
 * `false`: a wide screen is assumed, i.e. the full table is shown.
 */
export function useMediaQuery(query: string): boolean {
  const [matches, setMatches] = useState(() => {
    if (typeof window === 'undefined' || typeof window.matchMedia !== 'function') return false
    return window.matchMedia(query).matches
  })

  useEffect(() => {
    if (typeof window === 'undefined' || typeof window.matchMedia !== 'function') return
    const list = window.matchMedia(query)
    const onChange = (event: MediaQueryListEvent) => setMatches(event.matches)
    setMatches(list.matches)
    list.addEventListener('change', onChange)
    return () => list.removeEventListener('change', onChange)
  }, [query])

  return matches
}

/** Screens below the Tailwind `sm` breakpoint. */
export function useIsNarrow(): boolean {
  return useMediaQuery('(max-width: 639px)')
}
