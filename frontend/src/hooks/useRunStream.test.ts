import { describe, expect, it } from 'vitest'
import { mergeTelemetryWindow } from './queries'
import {
  MAX_LIVE_POINTS,
  applyStreamEvents,
  awaitingPostProcessing,
  livePollInterval,
  mergeLogs,
  type RunStreamState,
} from './useRunStream'
import { makeJob } from '@/components/domain/lifecycle.testing'
import type { JobStatus, LogLine, TelemetrySample } from '@/lib/types'

const EMPTY: RunStreamState = {
  connected: true,
  stage: null,
  status: null,
  step: 0,
  epoch: 0,
  totalSteps: null,
  etaSeconds: null,
  throughput: {},
  metrics: {},
  logs: [],
  telemetry: [],
  lastCheckpointStep: null,
  sampleSteps: [],
}

let seq = 0
const nextSeq = () => (seq += 1)

describe('live stream events', () => {
  it('the events in a batch are applied in a single update', () => {
    const next = applyStreamEvents(
      EMPTY,
      [
        ['metric', { key: 'train/loss', step: 1, value: 0.9 }],
        ['metric', { key: 'train/loss', step: 2, value: 0.8 }],
        ['log', { message: 'adim 2' }],
        ['progress', { step: 2, total_steps: 100 }],
        ['stage', { stage: 'training' }],
      ],
      nextSeq,
    )
    expect(next.metrics['train/loss']).toEqual([
      { step: 1, value: 0.9 },
      { step: 2, value: 0.8 },
    ])
    expect(next.logs).toHaveLength(1)
    expect(next.step).toBe(2)
    expect(next.totalSteps).toBe(100)
    expect(next.stage).toBe('training')
    // The previous state does not change (React state).
    expect(EMPTY.metrics).toEqual({})
  })

  it('a metric series does not grow without limit; the peak and the last point are kept', () => {
    let state = EMPTY
    for (let step = 1; step <= MAX_LIVE_POINTS * 5; step += 1) {
      const value = step === 1234 ? 99 : 1 / step
      state = applyStreamEvents(state, [['metric', { key: 'loss', step, value }]], nextSeq)
    }
    const loss = state.metrics.loss!
    expect(loss.length).toBeLessThanOrEqual(MAX_LIVE_POINTS)
    expect(loss[loss.length - 1]!.step).toBe(MAX_LIVE_POINTS * 5)
    expect(loss).toContainEqual({ step: 1234, value: 99 })
  })

  it('the reference of unchanged fields is kept (no needless re-render)', () => {
    const next = applyStreamEvents(EMPTY, [['progress', { step: 5 }]], nextSeq)
    expect(next.metrics).toBe(EMPTY.metrics)
    expect(next.logs).toBe(EMPTY.logs)
  })
})

describe('log history + live stream (GitHub #2)', () => {
  const line = (n: number, message = `satir ${n}`): LogLine => ({
    ts: '2026-10-25T10:00:00Z',
    level: 'INFO',
    message,
    seq: n,
  })

  it("a live log event uses the server's sequence number", () => {
    const next = applyStreamEvents(
      EMPTY,
      [['log', { type: 'log', level: 'INFO', message: 'adim 7', seq: 41 }]],
      nextSeq,
    )
    expect(next.logs).toEqual([expect.objectContaining({ message: 'adim 7', seq: 41 })])
  })

  it('on returning to the page the history comes first, an overlapping live line once, the new one last', () => {
    const history = [line(1), line(2), line(3)]
    const merged = mergeLogs(history, [line(3), line(4)])
    expect(merged.map((item) => item.seq)).toEqual([1, 2, 3, 4])
  })

  it('only the live stream without history; with no new lines the history itself is returned', () => {
    const live = [line(1)]
    expect(mergeLogs(undefined, live)).toBe(live)
    const history = [line(1), line(2)]
    expect(mergeLogs(history, [line(2)])).toBe(history)
  })

  it('the merged list stays within the limit; the newest lines are kept', () => {
    const history = [line(1), line(2), line(3)]
    const merged = mergeLogs(history, [line(4), line(5)], 3)
    expect(merged.map((item) => item.seq)).toEqual([3, 4, 5])
  })
})

describe('waiting for post-processing', () => {
  const finished = '2026-10-25T14:00:00Z'
  const at = (seconds: number) => Date.parse(finished) + seconds * 1000
  const job = (status: JobStatus, postProcessedAt: string | null | undefined) => ({
    status,
    finished_at: finished,
    run: { ...makeJob().run!, post_processed_at: postProcessedAt },
  })

  it('a finished job is waited on until the post-processing marker arrives, released when the window runs out', () => {
    expect(awaitingPostProcessing(job('completed', null), at(5))).toBe(true)
    expect(awaitingPostProcessing(job('cancelled', null), at(5))).toBe(true)
    expect(awaitingPostProcessing(job('completed', null), at(121))).toBe(false)
  })

  it('no wait if the marker arrived, the field is absent (old server) or the job is still running', () => {
    expect(awaitingPostProcessing(job('completed', finished), at(5))).toBe(false)
    expect(awaitingPostProcessing(job('completed', undefined), at(5))).toBe(false)
    expect(awaitingPostProcessing(job('running', null), at(5))).toBe(false)
    expect(awaitingPostProcessing(undefined, at(5))).toBe(false)
  })
})

describe('run page polling', () => {
  it('no polling while SSE is open; it comes back if the stream drops', () => {
    expect(livePollInterval(true, true, 5000)).toBe(false)
    expect(livePollInterval(true, false, 5000)).toBe(5000)
    expect(livePollInterval(false, false, 5000)).toBe(false)
  })
})

describe('incremental telemetry window', () => {
  const sample = (ts: string): TelemetrySample => ({
    ts,
    vram_used_mb: 1,
    vram_total_mb: 2,
    utilization_percent: null,
    temperature_c: null,
    power_watts: null,
    throttling: false,
    host_ram_used_mb: null,
    host_ram_total_mb: null,
  })

  it('adds new samples, drops repeats and those outside the window', () => {
    const previous = [sample('2026-09-26T10:00:00Z'), sample('2026-09-26T10:00:05Z')]
    const added = [sample('2026-09-26T10:00:05Z'), sample('2026-09-26T10:00:10Z')]
    const merged = mergeTelemetryWindow(previous, added, Date.parse('2026-09-26T10:00:03Z'))
    expect(merged.map((s) => s.ts)).toEqual(['2026-09-26T10:00:05Z', '2026-09-26T10:00:10Z'])
  })
})
