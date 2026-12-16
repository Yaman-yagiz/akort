/**
 * Komut paletini uygulamanin herhangi bir yerinden acmak icin.
 *
 * Neden bir olay: paletin acik/kapali durumu kendi bilesenine aittir.
 * Global bir store'a tasimak onu kalici hale getirirdi (sayfa
 * yenilendiginde acik acilir). Neden ayri dosya: bilesen dosyasindan
 * bilesen olmayan bir sey disari vermek React Fast Refresh'i bozar.
 */
export const COMMAND_PALETTE_OPEN_EVENT = 'akort:open-command-palette'

export function openCommandPalette() {
  window.dispatchEvent(new CustomEvent(COMMAND_PALETTE_OPEN_EVENT))
}

/** Kullanicinin isletim sistemine gore dogru degistirici tus etiketi. */
export function commandModifierLabel() {
  if (typeof navigator === 'undefined') return 'Ctrl'
  // `navigator.platform` kullanimdan kaldirildi. Chromium `userAgentData` verir;
  // Firefox ve Safari'de user-agent metni ("Macintosh", "iPhone") yeter.
  const hints = (navigator as Navigator & { userAgentData?: { platform?: string } }).userAgentData
  const platform = hints?.platform || navigator.userAgent
  return /mac|iphone|ipad/i.test(platform) ? '⌘' : 'Ctrl'
}
