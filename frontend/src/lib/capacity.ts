import type { CapacityBlocker, CapacityZone } from './types'

/**
 * Splits the capacity verdict in two: MEMORY (does it fit) and SUPPORT (does it run).
 *
 * The server sets the zone to "red" if there is a blocking issue (for example
 * bitsandbytes missing on Apple Silicon). The UI wrote this as "Kapasiteyi asiyor"
 * while "Doluluk %2,9" stood next to it. The real cause is an incompatibility,
 * not memory, and it is shown with a separate badge.
 */

/** Same thresholds as `capacity._zone` on the server. */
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
  // Without a blocker the server's zone is used as is; with a blocker the memory
  // zone is computed from the measured usage itself.
  return { unsupported, zone: unsupported ? memoryZone(result.utilization) : result.zone }
}
