import { describe, expect, it } from 'vitest'
import { isTelemetryStale, TELEMETRY_FRESH_SECONDS } from './telemetry'

describe('isTelemetryStale', () => {
  const now = Date.parse('2026-10-07T17:00:00Z')

  it('counts a measurement older than two minutes as stale', () => {
    const old = new Date(now - (TELEMETRY_FRESH_SECONDS + 1) * 1000).toISOString()
    expect(isTelemetryStale(old, now)).toBe(true)
  })

  it('does not count a fresh measurement or one with an unknown time as stale', () => {
    expect(isTelemetryStale(new Date(now - 30_000).toISOString(), now)).toBe(false)
    expect(isTelemetryStale(undefined, now)).toBe(false)
    expect(isTelemetryStale('gecersiz', now)).toBe(false)
  })
})
