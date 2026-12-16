/**
 * Metni panoya kopyalar; kopyalandiysa `true` doner.
 *
 * `navigator.clipboard` yalnizca guvenli baglamda (HTTPS ya da localhost)
 * vardir. Ofis agindan `http://<sunucu>:8080` ile acilan arayuzde tanimsizdir:
 * kopyalama dugmeleri sessizce hicbir sey yapmiyor, ustelik "kopyalandi"
 * diyordu. Bu durumda gizli bir metin alani ve `document.execCommand('copy')`
 * kullanilir; kullanici hareketinin (tiklama) icinde calisir.
 *
 * Donus degeri onemlidir: "kopyalandi" YALNIZCA gercekten kopyalandiysa
 * soylenir; aksi halde kullaniciya metni secip kopyalamasi soylenir.
 */
export async function copyText(text: string): Promise<boolean> {
  if (typeof navigator !== 'undefined' && navigator.clipboard?.writeText) {
    try {
      await navigator.clipboard.writeText(text)
      return true
    } catch {
      // Izin reddedildi ya da belge odakta degil: eski yola dusulur.
    }
  }
  return legacyCopy(text)
}

function legacyCopy(text: string): boolean {
  // eslint-disable-next-line @typescript-eslint/no-deprecated -- HTTP'de navigator.clipboard yok; standart yedek bu
  if (typeof document === 'undefined' || typeof document.execCommand !== 'function') return false
  // Acik bir modal odagi kendi icinde tutar; disaridaki alan secilemez.
  // Alan, odagi tutan diyalogun icine eklenir.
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
    // eslint-disable-next-line @typescript-eslint/no-deprecated -- HTTP'de navigator.clipboard yok; standart yedek bu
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
