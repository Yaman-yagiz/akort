/**
 * GPU telemetry is written while a job runs (or while the host agent is up). On
 * an idle machine the last sample is a measurement from an old job: on Arch
 * (RTX 4060), after a job finished, the UI kept showing "VRAM 3,91 GiB" and
 * "Frekans dusurme aktif" while the card was idle (595 MiB, 46 °C). A
 * measurement older than this is not shown as "now".
 */
export const TELEMETRY_FRESH_SECONDS = 120

export function isTelemetryStale(ts: string | null | undefined, now: number = Date.now()): boolean {
  if (!ts) return false
  const measured = new Date(ts).getTime()
  if (Number.isNaN(measured)) return false
  return (now - measured) / 1000 > TELEMETRY_FRESH_SECONDS
}
