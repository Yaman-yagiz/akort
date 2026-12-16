import { ApiError, BASE_URL, postStream } from './api'
import type { InferenceSession, InferenceStatus } from './types'

/**
 * Gelistirme amacli cikarim oturumlari: durum kumeleri, OpenAI uyumlu uc
 * adresi, akisli sohbet ve erisim ornekleri.
 *
 * Oturum kurumlara servis DEGILDIR: model denenir, olculur, raporlanir.
 * Uc Akort API'sinin arkasindadir (oturum ve API anahtariyla), motorun
 * kendi portu disariya acilmaz.
 */

export const ACTIVE_STATUSES: ReadonlySet<InferenceStatus> = new Set([
  'queued',
  'starting',
  'ready',
  'stopping',
])
export const TERMINAL_STATUSES: ReadonlySet<InferenceStatus> = new Set(['stopped', 'failed'])
/** Bu durumlarda sayfa sik yenilenir (birazdan degisecek). */
export const TRANSITIONAL_STATUSES: ReadonlySet<InferenceStatus> = new Set([
  'queued',
  'starting',
  'stopping',
])

/**
 * Motor adinin ceviri anahtari: `llama.cpp`'deki nokta i18next'te anahtar
 * ayiricidir (`inference.engines.llama.cpp` cozulmez, ham anahtar gorunurdu).
 */
export function engineKey(engine: string): string {
  return engine.replaceAll('.', '_')
}

export function statusTone(status: InferenceStatus): 'ok' | 'danger' | 'signal' | 'neutral' {
  if (status === 'ready') return 'ok'
  if (status === 'failed') return 'danger'
  if (status === 'starting' || status === 'queued' || status === 'stopping') return 'signal'
  return 'neutral'
}

/**
 * OpenAI istemcilerinin `base_url`'i: tarayicinin gordugu tam adres.
 * `base_path` sunucunun `/api/...` yoludur; API koku baska bir yerdeyse
 * (`VITE_API_BASE_URL`) ona gore kurulur.
 */
export function endpointUrl(session: Pick<InferenceSession, 'base_path'>, origin: string): string {
  const path = session.base_path.replace(/^\/api(?=\/)/, '')
  const root = /^https?:\/\//.test(BASE_URL) ? BASE_URL : `${origin}${BASE_URL}`
  return `${root.replace(/\/+$/, '')}${path}`
}

/** Erisim ornekleri. Anahtar ortam degiskeninden okunur; sayfaya yazilmaz. */
export function accessSnippets(
  baseUrl: string,
  model: string,
  poolingMode?: 'embed' | 'rerank',
): { curl: string; python: string } {
  if (poolingMode) return poolingSnippets(baseUrl, model, poolingMode)
  const curl = [
    `curl -sS ${baseUrl}/chat/completions \\`,
    `  -H "Authorization: Bearer $AKORT_API_TOKEN" \\`,
    `  -H "Content-Type: application/json" \\`,
    `  -d '{"model": "${model}", "messages": [{"role": "user", "content": "Merhaba"}], "max_tokens": 128}'`,
  ].join('\n')
  const python = [
    'import os',
    'from openai import OpenAI',
    '',
    `client = OpenAI(base_url="${baseUrl}", api_key=os.environ["AKORT_API_TOKEN"])`,
    'reply = client.chat.completions.create(',
    `    model="${model}",`,
    '    messages=[{"role": "user", "content": "Merhaba"}],',
    '    max_tokens=128,',
    ')',
    'print(reply.choices[0].message.content)',
  ].join('\n')
  return { curl, python }
}

/** Gomme (OpenAI `embeddings`) ve yeniden siralama (vLLM `rerank`) oturumunun ornekleri. */
function poolingSnippets(
  baseUrl: string,
  model: string,
  mode: 'embed' | 'rerank',
): { curl: string; python: string } {
  const header = [
    `  -H "Authorization: Bearer $AKORT_API_TOKEN" \\`,
    `  -H "Content-Type: application/json" \\`,
  ]
  if (mode === 'embed') {
    return {
      curl: [
        `curl -sS ${baseUrl}/embeddings \\`,
        ...header,
        `  -d '{"model": "${model}", "input": ["Kira sözleşmesi feshi"]}'`,
      ].join('\n'),
      python: [
        'import os',
        'from openai import OpenAI',
        '',
        `client = OpenAI(base_url="${baseUrl}", api_key=os.environ["AKORT_API_TOKEN"])`,
        `reply = client.embeddings.create(model="${model}", input=["Kira sözleşmesi feshi"])`,
        'print(len(reply.data[0].embedding))',
      ].join('\n'),
    }
  }
  return {
    curl: [
      `curl -sS ${baseUrl}/rerank \\`,
      ...header,
      `  -d '{"model": "${model}", "query": "Kira sözleşmesi nasıl feshedilir?", "documents": ["Fesih bildirimi yazılı yapılır.", "Tapu harcı alıcıya aittir."]}'`,
    ].join('\n'),
    python: [
      'import os',
      'import httpx',
      '',
      `reply = httpx.post(`,
      `    "${baseUrl}/rerank",`,
      '    headers={"Authorization": f"Bearer {os.environ[\'AKORT_API_TOKEN\']}"},',
      '    json={',
      '        "query": "Kira sözleşmesi nasıl feshedilir?",',
      '        "documents": ["Fesih bildirimi yazılı yapılır.", "Tapu harcı alıcıya aittir."],',
      '    },',
      ')',
      'print(reply.json()["results"])',
    ].join('\n'),
  }
}

/** Sona kalan dakika (yuvarlanmis, en az 0); bitis yoksa null. */
export function remainingMinutes(expiresAt: string | null, now: number): number | null {
  if (!expiresAt) return null
  const ms = new Date(expiresAt).getTime() - now
  if (!Number.isFinite(ms)) return null
  return Math.max(0, Math.round(ms / 60_000))
}

export interface ChatMessage {
  role: 'system' | 'user' | 'assistant'
  content: string
}

export interface ChatParams {
  max_tokens: number
  temperature: number
  top_p?: number
}

export interface ChatResult {
  text: string
  /** Akilli modelin dusunce metni (vLLM `reasoning_content`), varsa. */
  reasoning: string
  usage: { prompt_tokens?: number; completion_tokens?: number } | null
  /** Ilk parcaya kadar gecen sure (ms). */
  ttftMs: number | null
  totalMs: number
  finishReason: string | null
  /** Metin tasiyan akis parcasi sayisi (hiz yalnizca 2+ parcada olculur). */
  chunks?: number
}

/**
 * SSE govdesini satir satir okur; her `data:` olayini cozulmus JSON olarak
 * verir. `[DONE]` akisi bitirir. Bozuk satir atlanir (motorun yorumlari).
 */
export async function readSse(
  response: Response,
  onEvent: (event: Record<string, unknown>) => void,
): Promise<void> {
  const reader = response.body?.getReader()
  if (!reader) return
  const decoder = new TextDecoder()
  let buffer = ''
  for (;;) {
    const { value, done } = await reader.read()
    if (done) break
    buffer += decoder.decode(value, { stream: true })
    let newline = buffer.indexOf('\n')
    while (newline >= 0) {
      const line = buffer.slice(0, newline).trim()
      buffer = buffer.slice(newline + 1)
      newline = buffer.indexOf('\n')
      if (!line.startsWith('data:')) continue
      const data = line.slice(5).trim()
      if (data === '[DONE]') return
      try {
        onEvent(JSON.parse(data) as Record<string, unknown>)
      } catch {
        // Yarim ya da JSON olmayan satir: yok sayilir.
      }
    }
  }
}

/** Oturumla akisli sohbet; her parca `onDelta` ile gelir. */
export async function streamChat(
  sessionId: string,
  messages: ChatMessage[],
  params: ChatParams,
  {
    signal,
    onDelta,
    now = () => performance.now(),
  }: {
    signal?: AbortSignal
    onDelta: (text: string, reasoning: string) => void
    now?: () => number
  },
): Promise<ChatResult> {
  const started = now()
  const response = await postStream(
    `/v1/inference/sessions/${sessionId}/v1/chat/completions`,
    {
      messages,
      ...params,
      stream: true,
      stream_options: { include_usage: true },
    },
    signal,
  )
  let text = ''
  let reasoning = ''
  let ttftMs: number | null = null
  let usage: ChatResult['usage'] = null
  let finishReason: string | null = null
  let chunks = 0
  let streamError: Record<string, unknown> | null = null
  await readSse(response, (event) => {
    // Akis basladiktan sonra cikan motor hatasi (vLLM ve transformers motoru
    // ayni bicimde yollar): basarili ama bos bir yanit gibi gosterilmez.
    if (event.error && typeof event.error === 'object') {
      streamError = event.error as Record<string, unknown>
      return
    }
    if (event.usage && typeof event.usage === 'object') {
      usage = event.usage as ChatResult['usage']
    }
    const choices = Array.isArray(event.choices) ? event.choices : []
    for (const choice of choices as Array<Record<string, unknown>>) {
      const delta = (choice.delta ?? {}) as Record<string, unknown>
      const piece = typeof delta.content === 'string' ? delta.content : ''
      const thought = typeof delta.reasoning_content === 'string' ? delta.reasoning_content : ''
      if ((piece || thought) && ttftMs === null) ttftMs = now() - started
      text += piece
      reasoning += thought
      if (typeof choice.finish_reason === 'string') finishReason = choice.finish_reason
      if (piece || thought) {
        chunks += 1
        onDelta(text, reasoning)
      }
    }
  })
  const failure = streamError as Record<string, unknown> | null
  if (failure) {
    const status = Number(failure.code) || 502
    throw new ApiError(status, {
      code: 'engine_error',
      message: String(failure.message ?? ''),
      detail: { status },
    })
  }
  // Metin de bitis nedeni de yoksa akis yarida kesilmistir (motor coktu,
  // baglanti koptu): bos yanit basari sayilmaz.
  if (!text && !reasoning && finishReason === null) {
    throw new ApiError(502, { code: 'inference_stream_incomplete', message: '', detail: {} })
  }
  return { text, reasoning, usage, ttftMs, totalMs: now() - started, finishReason, chunks }
}

/**
 * Akis basina cozumleme hizi (token/sn); olculemiyorsa null.
 *
 * Ilk parcadan sonuncuya kadar gecen sure olculur. Yanit tek parcada
 * geldiyse (kisa yanit; transformers motoru kelime kelime yollar) bu sure
 * sifira yakindir: 3 token icin "20.000 token/sn" gosteriliyordu.
 */
export function decodeRate(result: ChatResult): number | null {
  const tokens = result.usage?.completion_tokens
  if (!tokens || tokens < 2 || result.ttftMs === null) return null
  if (result.chunks !== undefined && result.chunks < 2) return null
  const seconds = (result.totalMs - result.ttftMs) / 1000
  return seconds >= MIN_DECODE_SECONDS ? (tokens - 1) / seconds : null
}

/** Bundan kisa olcum araligi anlamli bir hiz vermez. */
const MIN_DECODE_SECONDS = 0.02

/** Son yanitin kullandigi baglam (istem + uretilen token); bilinmiyorsa null. */
export function contextUsed(result: ChatResult | undefined): number | null {
  const usage = result?.usage
  if (!usage || typeof usage.prompt_tokens !== 'number') return null
  return usage.prompt_tokens + (usage.completion_tokens ?? 0)
}
