import { useEffect, useState } from 'react'

/**
 * CSS medya sorgusunu React durumuna baglar.
 *
 * Neden JS ile: tabloyu hem tablo hem kart olarak basip birini CSS ile
 * gizlemek DOM'u ikiye katlar ve ayni metin sayfada iki kez bulunur.
 * Yalnizca birini render etmek hem hafif hem de erisilebilirlik araclari
 * icin dogrudur.
 *
 * `matchMedia` olmayan ortamlarda (eski jsdom, sunucu tarafi) `false`
 * doner: genis ekran varsayilir, yani tam tablo gosterilir.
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

/** Tailwind `sm` esiginin altindaki ekranlar. */
export function useIsNarrow(): boolean {
  return useMediaQuery('(max-width: 639px)')
}
