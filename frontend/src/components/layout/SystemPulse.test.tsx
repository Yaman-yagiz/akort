import { act, screen } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { useUiStore } from '@/store/ui'
import { renderWithProviders } from '@/test/utils'
import { SystemPulse } from './SystemPulse'

/**
 * Real bug (BUG-ui-13): the sidebar pulse fetched the full infrastructure
 * summary (`/v1/infrastructure`, median 478 ms, worst 4.4 s) every 10 seconds
 * on every page, even with the tab in the background. The pulse now polls the
 * light `/v1/dashboard/pulse` endpoint every 15-30 s and does not poll while
 * the tab is hidden.
 */

const PULSE = {
  running_jobs: 0,
  queued_jobs: 0,
  pending_approvals: 0,
  queue_length: 2,
  disk: { used_percent: 81.6, threshold_percent: 85, over_threshold: false },
  vram: { used_mb: 1330, total_mb: 49152 },
}

let urls: string[] = []

function setVisibility(state: 'visible' | 'hidden') {
  Object.defineProperty(document, 'visibilityState', { configurable: true, get: () => state })
  document.dispatchEvent(new Event('visibilitychange'))
}

const pulseCalls = () => urls.filter((url) => url.includes('/v1/dashboard/pulse')).length

beforeEach(() => {
  urls = []
  vi.useFakeTimers()
  useUiStore.setState({ activeProjectId: 'p1' })
  vi.stubGlobal(
    'fetch',
    vi.fn(async (input: RequestInfo | URL) => {
      const url = typeof input === 'string' ? input : input.toString()
      urls.push(url)
      return new Response(JSON.stringify(PULSE), {
        status: 200,
        headers: { 'content-type': 'application/json' },
      })
    }),
  )
})

afterEach(() => {
  setVisibility('visible')
  vi.useRealTimers()
  vi.unstubAllGlobals()
})

describe('SystemPulse', () => {
  it('uses the light pulse endpoint; does not fetch the infrastructure summary', async () => {
    renderWithProviders(<SystemPulse />, { route: '/app' })
    await act(() => vi.advanceTimersByTimeAsync(0))

    expect(screen.getByText('2')).toBeInTheDocument()
    expect(pulseCalls()).toBe(1)
    expect(urls[0]).toContain('project_id=p1')
    expect(urls.some((url) => url.includes('/v1/infrastructure'))).toBe(false)
  })

  it('the interval is between 15 and 30 s', async () => {
    renderWithProviders(<SystemPulse />, { route: '/app' })
    await act(() => vi.advanceTimersByTimeAsync(0))
    expect(pulseCalls()).toBe(1)

    // Does not poll more often than every 15 s...
    await act(() => vi.advanceTimersByTimeAsync(14_900))
    expect(pulseCalls()).toBe(1)
    // ...but does not exceed 30 s either.
    await act(() => vi.advanceTimersByTimeAsync(15_100))
    expect(pulseCalls()).toBe(2)
  })

  it('does not poll while the tab is hidden, resumes when visible', async () => {
    renderWithProviders(<SystemPulse />, { route: '/app' })
    await act(() => vi.advanceTimersByTimeAsync(0))
    expect(pulseCalls()).toBe(1)

    act(() => setVisibility('hidden'))
    await act(() => vi.advanceTimersByTimeAsync(120_000))
    expect(pulseCalls()).toBe(1)

    act(() => setVisibility('visible'))
    await act(() => vi.advanceTimersByTimeAsync(30_000))
    expect(pulseCalls()).toBeGreaterThan(1)
  })
})

describe('SystemPulse: stale measurement', () => {
  it('does not show a stale VRAM measurement left over from a job as "now"', async () => {
    const stale = {
      ...PULSE,
      vram: { used_mb: 4004, total_mb: 8188, ts: new Date(Date.now() - 30 * 60_000).toISOString() },
    }
    vi.stubGlobal(
      'fetch',
      vi.fn(
        async () =>
          new Response(JSON.stringify(stale), {
            status: 200,
            headers: { 'content-type': 'application/json' },
          }),
      ),
    )
    renderWithProviders(<SystemPulse />, { route: '/app' })
    await act(() => vi.advanceTimersByTimeAsync(0))
    expect(screen.queryByText('3,91 GiB')).not.toBeInTheDocument()
    expect(screen.getByText('—')).toBeInTheDocument()
  })
})
