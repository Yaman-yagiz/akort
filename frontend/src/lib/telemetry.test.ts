import { describe, expect, it } from 'vitest'
import { isTelemetryStale, TELEMETRY_FRESH_SECONDS } from './telemetry'

describe('isTelemetryStale', () => {
  const now = Date.parse('2026-10-07T17:00:00Z')

  it('iki dakikadan eski olcumu eski sayar', () => {
    const old = new Date(now - (TELEMETRY_FRESH_SECONDS + 1) * 1000).toISOString()
    expect(isTelemetryStale(old, now)).toBe(true)
  })

  it('taze olcumu ve zamani bilinmeyen olcumu eski saymaz', () => {
    expect(isTelemetryStale(new Date(now - 30_000).toISOString(), now)).toBe(false)
    expect(isTelemetryStale(undefined, now)).toBe(false)
    expect(isTelemetryStale('gecersiz', now)).toBe(false)
  })
})
