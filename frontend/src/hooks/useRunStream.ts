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
 * Anahtar basina tutulan canli metrik noktasi. Asilinca seri sekli korunarak
 * yariya seyreltilir (min/max, ilk/son dahil). Eskiden her metrik olayinda
 * TUM seri kopyalaniyordu: 20k adimlik kosuda O(n^2) is ve donan sekme.
 */
export const MAX_LIVE_POINTS = 2000
/**
 * Olaylar bu aralikla toplu islenir. Egitim saniyede onlarca log/metrik
 * olayi uretebilir; her biri ayri bir durum guncellemesi ve render demekti.
 */
export const STREAM_FLUSH_MS = 200

type StreamEvent = [type: string, data: Record<string, unknown>]

function appendTail<T>(items: T[], added: T[], cap: number): T[] {
  const merged = items.concat(added)
  return merged.length > cap ? merged.slice(merged.length - cap) : merged
}

/** Biriken olaylari TEK durum guncellemesinde uygular (saf fonksiyon). */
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
          // Sunucu satirin kayitli sirasini gonderir: gecmisle birlestirme
          // (`mergeLogs`) bu numaraya dayanir.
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
 * Kayitli log gecmisi + canli akis. Kosan egitimin sayfasina donulunce akis
 * yalnizca baglantidan sonrakini tasir; onceki satirlar `GET /runs/{id}/logs`'tan
 * gelir. Eskiden kosan egitimde gecmis hic cekilmiyordu: sayfadan cikip donunce
 * loglar kayboluyordu (GitHub #2). Iki taraf sunucunun sira numarasiyla
 * birlesir; ortusen satir bir kez yer alir.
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
   * Her olayda (toplu islemeden ONCE) cagrilir: sorgu gecersizlestirme icin.
   * Baglanti her acildiginda `open` sozde olayi da gelir.
   */
  onEvent?: (type: string, data: Record<string, unknown>) => void
}

/**
 * Canli egitim akisi (SSE): log, ilerleme, metrik ve GPU telemetrisi.
 * Kimlik URL'de token olarak DEGIL, tek kullanimlik bir biletle tasinir
 * (`openEventStream`); baglanti koparsa yeni biletle yeniden baglanilir.
 *
 * Olaylar `STREAM_FLUSH_MS` araligiyla toplu uygulanir; metrik serileri
 * `MAX_LIVE_POINTS` ile sinirlidir, bu yuzden her guncelleme sinirli is yapar.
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
        // Baglanti (yeniden) acildi: koptugu surede kacan olaylar icin bir
        // kez tazelenir (sozde olay: `open`).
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

/** Son-islemin (model versiyonu, retention, repro) hukumden sonra beklendigi en uzun sure. */
export const POST_PROCESSING_WAIT_MS = 120_000

/**
 * Is bitti ama son-islem henuz bitmedi mi (`run.post_processed_at === null`).
 *
 * Hukum son-islemden ONCE yayimlanir; bu surede model versiyonu henuz yoktur.
 * Alan hic yoksa (eski sunucu) beklenmez. Isaret, son-islemi kosmayan islerde
 * (hazirlikta dusen, sahipsiz kalan) hic gelmez: bitisten bu yana pencere
 * dolduysa beklenmez.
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
 * Hukumden sonra son-islemi bekler; beklerken `true` doner. Isaret gelince (SSE
 * `post_processed` isi tazeler ya da yoklama) versiyonlari, checkpoint'leri
 * (retention) ve uyarilari BIR kez tazeler. Pencere dolunca kendiliginden birakir.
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

/** Kosu sayfasinin yoklama araligi: SSE baglantisi acikken yoklama YOK. */
export function livePollInterval(
  active: boolean,
  streamConnected: boolean,
  intervalMs: number,
): number | false {
  if (!active) return false
  return streamConnected ? false : intervalMs
}

/**
 * SSE olaylarini sorgu gecersizlestirmeye cevirir.
 *
 * SSE acikken kosu sayfasi yoklamaz; durum/asama/hata olayi isi, checkpoint
 * olayi checkpoint listesini, uretim ornegi olayi ornekleri tazeler. Boylece
 * her 5 sn'de bir tam is detayi (kaynak ozeti dahil) cekilmez.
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
        // Son-islem bitti: is (`post_processed_at`) tazelenir; sayfa isaretin
        // gelisiyle versiyonlari, checkpoint'leri ve uyarilari bir kez tazeler.
        type === 'post_processed'
      ) {
        void client.invalidateQueries({ queryKey: queryKeys.job(jobId) })
      }
      if (type === 'open') {
        // Baglanti (yeniden) acildi: koptugu surede yazilan loglar gecmisten gelir.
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
