import type { CapacityBlocker, CapacityZone } from './types'

/**
 * Kapasite hukmunu ikiye ayirir: BELLEK (sigar mi) ve DESTEK (calisir mi).
 *
 * Sunucu, engelleyici bir sorun (ornegin bitsandbytes'in Apple Silicon'da
 * olmamasi) varsa bolgeyi "red" yapar. Arayuz bunu "Kapasiteyi asiyor"
 * diye yaziyordu; yaninda "Doluluk %2,9" dururken. Asil neden bellek degil
 * uyumsuzluktur ve ayri bir rozetle gosterilir.
 */

/** Sunucudaki `capacity._zone` ile ayni esikler. */
export const YELLOW_THRESHOLD = 0.85

export function memoryZone(utilization: number): CapacityZone {
  if (utilization > 1) return 'red'
  if (utilization >= YELLOW_THRESHOLD) return 'yellow'
  return 'green'
}

export function isUnsupported(blockers: CapacityBlocker[]): boolean {
  return blockers.some((blocker) => blocker.severity === 'error')
}

export function capacityVerdict(result: {
  zone: CapacityZone
  utilization: number
  blockers: CapacityBlocker[]
}): { unsupported: boolean; zone: CapacityZone } {
  const unsupported = isUnsupported(result.blockers)
  // Engel yoksa sunucunun bolgesi aynen kullanilir; engel varsa bellek
  // bolgesi olculen dolulugun kendisinden hesaplanir.
  return { unsupported, zone: unsupported ? memoryZone(result.utilization) : result.zone }
}
