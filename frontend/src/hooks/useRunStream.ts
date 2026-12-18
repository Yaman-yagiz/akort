import { useQueryClient } from '@tanstack/react-query'
import { useCallback, useEffect, useRef, useState } from 'react'
import { appendBounded } from '@/components/charts/downsample'
import { queryKeys } from '@/hooks/queries'
import { openEventStream } from '@/lib/api'
import type { JobDetail, LogLine, TelemetrySample, Uuid } from '@/lib/types'

export interface LiveMetricPoint {
  step: number
  value: number
}

export interface RunStreamState {
  connected: boolean
  stage: string | null
  status: string | null
  step: number
  epoch: number
  totalSteps: number | null
  etaSeconds: number | null
  throughput: Record<string, number>
  metrics: Record<string, LiveMetricPoint[]>
  logs: LogLine[]
  telemetry: TelemetrySample[]
  lastCheckpointStep: number | null
  sampleSteps: number[]
}

const INITIAL: RunStreamState = {
  connected: false,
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

const MAX_LOGS = 5000
const MAX_TELEMETRY = 720
/**
 * Live metric points kept per key. When exceeded, the series is thinned to half
 * while keeping its shape (min/max, first/last included). Every metric event
 * used to copy the WHOLE series: O(n^2) work and a frozen tab on a 20k-step run.
 */
export const MAX_LIVE_POINTS = 2000
/**
 * Events are processed in batches at this interval. Training can produce dozens
 * of log/metric events per second; each one meant a separate state update and render.
 */
export const STREAM_FLUSH_MS = 200

type StreamEvent = [type: string, data: Record<string, unknown>]

function appendTail<T>(items: T[], added: T[], cap: number): T[] {
  const merged = items.concat(added)
  return merged.length > cap ? merged.slice(merged.length - cap) : merged
}

/** Applies the accumulated events in ONE state update (pure function). */
export function applyStreamEvents(
  previous: RunStreamState,
  events: StreamEvent[],
  nextSeq: () => number,
): RunStreamState {
  const next: RunStreamState = { ...previous }
  const points: Record<string, LiveMetricPoint[]> = {}
  const logs: LogLine[] = []
  const telemetry: TelemetrySample[] = []
  let sampleSteps: Set<number> | null = null

  for (const [type, data] of events) {
    switch (type) {
      case 'progress':
        next.step = Number(data.step ?? next.step)
        next.epoch = Number(data.epoch ?? next.epoch)
        next.totalSteps = (data.total_steps as number | null) ?? next.totalSteps
        next.etaSeconds = (data.eta_seconds as number | null) ?? next.etaSeconds
        next.throughput = (data.throughput as Record<string, number>) ?? next.throughput
        break
      case 'metric': {
        const key = String(data.key)
        ;(points[key] ??= []).push({
          step: Number(data.step ?? 0),
          value: Number(data.value ?? 0),
        })
        break
      }
      case 'log':
        logs.push({
          ts: String(data.ts ?? new Date().toISOString()),
          level: String(data.level ?? 'INFO'),
          message: String(data.message ?? ''),
          // The server sends the line's stored sequence number: merging with history
          // (`mergeLogs`) relies on this number.
          seq: typeof data.seq === 'number' ? data.seq : nextSeq(),
        })
        break
      case 'telemetry':
        telemetry.push({
          ts: String(data.ts ?? new Date().toISOString()),
          vram_used_mb: Number(data.vram_used_mb ?? 0),
          vram_total_mb: Number(data.vram_total_mb ?? 0),
          utilization_percent: data.utilization == null ? null : Number(data.utilization),
          temperature_c: (data.temperature_c as number | null) ?? null,
          power_watts: (data.power_watts as number | null) ?? null,
          throttling: Boolean(data.throttling),
          host_ram_used_mb: (data.host_ram_used_mb as number | null) ?? null,
          host_ram_total_mb: (data.host_ram_total_mb as number | null) ?? null,
        })
        break
      case 'stage':
        next.stage = String(data.stage ?? next.stage)
        break
      case 'status':
        next.status = String(data.status ?? next.status)
        break
      case 'checkpoint':
        next.lastCheckpointStep = Number(data.step ?? 0)
        break
      case 'sample_generation':
        sampleSteps ??= new Set(previous.sampleSteps)
        sampleSteps.add(Number(data.step ?? 0))
        break
      default:
        break
    }
  }

  const keys = Object.keys(points)
  if (keys.length > 0) {
    const metrics = { ...previous.metrics }
    for (const key of keys) {
      metrics[key] = appendBounded(
        previous.metrics[key] ?? [],
        points[key]!,
        MAX_LIVE_POINTS,
        (point) => point.value,
      )
    }
    next.metrics = metrics
  }
  if (logs.length > 0) next.logs = appendTail(previous.logs, logs, MAX_LOGS)
  if (telemetry.length > 0) {
    next.telemetry = appendTail(previous.telemetry, telemetry, MAX_TELEMETRY)
  }
  if (sampleSteps) next.sampleSteps = [...sampleSteps]
  return next
}

/**
 * Stored log history + live stream. When you return to a running training's page,
 * the stream carries only what comes after the connection; earlier lines come from
 * `GET /runs/{id}/logs`. History used to be never fetched for a running training:
 * leaving the page and coming back lost the logs (GitHub #2). The two sides merge
 * by the server's sequence number; an overlapping line appears once.
 */
export function mergeLogs(
  history: LogLine[] | undefined,
  live: LogLine[],
  cap: number = MAX_LOGS,
): LogLine[] {
  if (!history?.length) return live
  const last = history[history.length - 1]!.seq
  const fresh = live.filter((line) => line.seq > last)
  return fresh.length > 0 ? appendTail(history, fresh, cap) : history
}

export interface RunStreamOptions {
  /**
   * Called on every event (BEFORE batch processing): for query invalidation.
   * Every time the connection opens, the `open` pseudo-event arrives too.
   */
  onEvent?: (type: string, data: Record<string, unknown>) => void
}

/**
 * Live training stream (SSE): logs, progress, metrics and GPU telemetry.
 * Identity is NOT carried as a token in the URL but with a single-use ticket
 * (`openEventStream`); if the connection drops, it reconnects with a new ticket.
 *
 * Events are applied in batches at the `STREAM_FLUSH_MS` interval; metric series
 * are capped by `MAX_LIVE_POINTS`, so every update does bounded work.
 */
export function useRunStream(
  runId: Uuid | undefined,
  enabled: boolean,
  options: RunStreamOptions = {},
): RunStreamState {
  const [state, setState] = useState<RunStreamState>(INITIAL)
  const sequenceRef = useRef(0)
  const onEventRef = useRef(options.onEvent)
  useEffect(() => {
    onEventRef.current = options.onEvent
  })

  useEffect(() => {
    if (!runId || !enabled) return
    setState((previous) => ({ ...previous, connected: false }))

    let pending: StreamEvent[] = []
    let timer: ReturnType<typeof setTimeout> | null = null
    const nextSeq = () => {
      sequenceRef.current += 1
      return sequenceRef.current
    }
    const flush = () => {
      timer = null
      const batch = pending
      pending = []
      if (batch.length > 0) setState((previous) => applyStreamEvents(previous, batch, nextSeq))
    }

    const close = openEventStream(`/v1/runs/${runId}/stream`, {
      onOpen: () => {
        // The connection (re)opened: refreshed once for events missed while it was
        // down (pseudo-event: `open`).
        onEventRef.current?.('open', {})
        setState((previous) => ({ ...previous, connected: true }))
      },
      onError: () => setState((previous) => ({ ...previous, connected: false })),
      onEvent: (type, raw) => {
        const data = (raw ?? {}) as Record<string, unknown>
        onEventRef.current?.(type, data)
        pending.push([type, data])
        if (timer === null) timer = setTimeout(flush, STREAM_FLUSH_MS)
      },
    })

    return () => {
      close()
      if (timer !== null) clearTimeout(timer)
      pending = []
      setState((previous) => ({ ...previous, connected: false }))
    }
  }, [runId, enabled])

  return state
}

/** Longest time post-processing (model version, retention, repro) is awaited after the verdict. */
export const POST_PROCESSING_WAIT_MS = 120_000

/**
 * Is the job finished but post-processing not yet done (`run.post_processed_at === null`).
 *
 * The verdict is published BEFORE post-processing; during that time there is no model
 * version yet. If the field is missing (old server), nothing is awaited. The marker never
 * arrives for jobs that do not run post-processing (failed in preparation, orphaned):
 * if the window since the finish has passed, nothing is awaited.
 */
export function awaitingPostProcessing(
  job: Pick<JobDetail, 'status' | 'finished_at' | 'run'> | undefined,
  now: number = Date.now(),
): boolean {
  if (!job?.run || !POST_PROCESSED_STATUSES.has(job.status)) return false
  if (job.run.post_processed_at !== null) return false
  const finished = job.finished_at ? Date.parse(job.finished_at) : Number.NaN
  return Number.isFinite(finished) && now - finished < POST_PROCESSING_WAIT_MS
}

const POST_PROCESSED_STATUSES = new Set(['completed', 'failed', 'cancelled'])

/**
 * Waits for post-processing after the verdict; returns `true` while waiting. When the
 * marker arrives (SSE `post_processed` refreshes the job, or polling), it refreshes the
 * versions, checkpoints (retention) and warnings ONCE. Gives up by itself when the
 * window ends.
 */
export function usePostProcessingWait(job: JobDetail | undefined): boolean {
  const client = useQueryClient()
  const [, setTick] = useState(0)
  const waiting = awaitingPostProcessing(job)
  const finishedAt = job?.finished_at
  const runId = job?.run?.id
  const postProcessedAt = job?.run?.post_processed_at
  const sawPending = useRef(false)

  useEffect(() => {
    if (!waiting || !finishedAt) return
    const left = POST_PROCESSING_WAIT_MS - (Date.now() - Date.parse(finishedAt))
    const timer = setTimeout(() => setTick((tick) => tick + 1), Math.max(left, 0) + 50)
    return () => clearTimeout(timer)
  }, [waiting, finishedAt])

  useEffect(() => {
    if (!runId) return
    if (postProcessedAt === null) {
      sawPending.current = true
    } else if (postProcessedAt && sawPending.current) {
      sawPending.current = false
      void client.invalidateQueries({ queryKey: ['run-versions', runId] })
      void client.invalidateQueries({ queryKey: queryKeys.runCheckpoints(runId) })
      void client.invalidateQueries({ queryKey: queryKeys.runWarnings(runId) })
    }
  }, [client, runId, postProcessedAt])

  return waiting
}

/** Polling interval of the run page: NO polling while the SSE connection is open. */
export function livePollInterval(
  active: boolean,
  streamConnected: boolean,
  intervalMs: number,
): number | false {
  if (!active) return false
  return streamConnected ? false : intervalMs
}

/**
 * Turns SSE events into query invalidations.
 *
 * While SSE is open the run page does not poll; a status/stage/error event
 * refreshes the job, a checkpoint event the checkpoint list, a generation sample
 * event the samples. So the full job detail (resource summary included) is not
 * fetched every 5 s.
 */
export function useRunStreamInvalidation(jobId: Uuid | undefined, runId: Uuid | undefined) {
  const client = useQueryClient()
  return useCallback(
    (type: string) => {
      if (!jobId || !runId) return
      if (
        type === 'open' ||
        type === 'status' ||
        type === 'stage' ||
        type === 'error' ||
        // Post-processing finished: the job (`post_processed_at`) is refreshed; on the
        // marker's arrival the page refreshes versions, checkpoints and warnings once.
        type === 'post_processed'
      ) {
        void client.invalidateQueries({ queryKey: queryKeys.job(jobId) })
      }
      if (type === 'open') {
        // The connection (re)opened: logs written while it was down come from history.
        void client.invalidateQueries({ queryKey: queryKeys.runLogs(runId) })
      }
      if (type === 'checkpoint') {
        void client.invalidateQueries({ queryKey: queryKeys.runCheckpoints(runId) })
      }
      if (type === 'sample_generation') {
        void client.invalidateQueries({ queryKey: queryKeys.runSamples(runId) })
      }
      if (type === 'warning') {
        void client.invalidateQueries({ queryKey: queryKeys.runWarnings(runId) })
      }
    },
    [client, jobId, runId],
  )
}
