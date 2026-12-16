/**
 * GPU telemetrisi is kosarken (ya da host ajani acikken) yazilir. Bos
 * makinede son ornek eski bir isin olcumudur: Arch'ta (RTX 4060) is bittikten
 * sonra arayuz "VRAM 3,91 GiB" ve "Frekans dusurme aktif" gostermeye devam
 * ediyordu, kart bostaydi (595 MiB, 46 °C). Bu sureden eski olcum "simdi"
 * gibi gosterilmez.
 */
export const TELEMETRY_FRESH_SECONDS = 120

export function isTelemetryStale(ts: string | null | undefined, now: number = Date.now()): boolean {
  if (!ts) return false
  const measured = new Date(ts).getTime()
  if (Number.isNaN(measured)) return false
  return (now - measured) / 1000 > TELEMETRY_FRESH_SECONDS
}
