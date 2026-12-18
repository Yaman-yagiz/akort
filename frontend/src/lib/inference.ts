import { ApiError, BASE_URL, postStream } from './api'
import type { InferenceSession, InferenceStatus } from './types'

/**
 * Development inference sessions: status sets, OpenAI-compatible endpoint
 * address, streaming chat and access examples.
 *
 * A session is NOT a service for organizations: the model is tried, measured,
 * reported. The endpoint is behind the Akort API (with session and API key);
 * the engine's own port is not exposed.
 */

export const ACTIVE_STATUSES: ReadonlySet<InferenceStatus> = new Set([
  'queued',
  'starting',
  'ready',
  'stopping',
])
export const TERMINAL_STATUSES: ReadonlySet<InferenceStatus> = new Set(['stopped', 'failed'])
/** In these states the page refreshes often (it will change soon). */
export const TRANSITIONAL_STATUSES: ReadonlySet<InferenceStatus> = new Set([
  'queued',
  'starting',
  'stopping',
])

/**
 * Translation key of the engine name: the dot in `llama.cpp` is the key separator
 * in i18next (`inference.engines.llama.cpp` does not resolve; the raw key showed).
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
 * `base_url` for OpenAI clients: the full address the browser sees.
 * `base_path` is the server's `/api/...` path; if the API root is elsewhere
 * (`VITE_API_BASE_URL`), it is built accordingly.
 */
export function endpointUrl(session: Pick<InferenceSession, 'base_path'>, origin: string): string {
  const path = session.base_path.replace(/^\/api(?=\/)/, '')
  const root = /^https?:\/\//.test(BASE_URL) ? BASE_URL : `${origin}${BASE_URL}`
  return `${root.replace(/\/+$/, '')}${path}`
}

/** Access examples. The key is read from an environment variable; it is not written to the page. */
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
    `  -d '{"model": "${model}", "messages": [{"role": "user", "content": "Hello"}], "max_tokens": 128}'`,
  ].join('\n')
  const python = [
    'import os',
    'from openai import OpenAI',
    '',
    `client = OpenAI(base_url="${baseUrl}", api_key=os.environ["AKORT_API_TOKEN"])`,
    'reply = client.chat.completions.create(',
    `    model="${model}",`,
    '    messages=[{"role": "user", "content": "Hello"}],',
    '    max_tokens=128,',
    ')',
    'print(reply.choices[0].message.content)',
  ].join('\n')
  return { curl, python }
}

/** Examples for an embedding (OpenAI `embeddings`) and reranking (vLLM `rerank`) session. */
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
        `  -d '{"model": "${model}", "input": ["Termination of a lease agreement"]}'`,
      ].join('\n'),
      python: [
        'import os',
        'from openai import OpenAI',
        '',
        `client = OpenAI(base_url="${baseUrl}", api_key=os.environ["AKORT_API_TOKEN"])`,
        `reply = client.embeddings.create(model="${model}", input=["Termination of a lease agreement"])`,
        'print(len(reply.data[0].embedding))',
      ].join('\n'),
    }
  }
  return {
    curl: [
      `curl -sS ${baseUrl}/rerank \\`,
      ...header,
      `  -d '{"model": "${model}", "query": "How is a lease agreement terminated?", "documents": ["Notice of termination must be given in writing.", "The title deed fee is paid by the buyer."]}'`,
    ].join('\n'),
    python: [
      'import os',
      'import httpx',
      '',
      `reply = httpx.post(`,
      `    "${baseUrl}/rerank",`,
      '    headers={"Authorization": f"Bearer {os.environ[\'AKORT_API_TOKEN\']}"},',
      '    json={',
      '        "query": "How is a lease agreement terminated?",',
      '        "documents": ["Notice of termination must be given in writing.", "The title deed fee is paid by the buyer."],',
      '    },',
      ')',
      'print(reply.json()["results"])',
    ].join('\n'),
  }
}

/** Minutes remaining (rounded, at least 0); null if there is no end. */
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
  /** The reasoning model's thinking text (vLLM `reasoning_content`), if any. */
  reasoning: string
  usage: { prompt_tokens?: number; completion_tokens?: number } | null
  /** Time until the first chunk (ms). */
  ttftMs: number | null
  totalMs: number
  finishReason: string | null
  /** Number of stream chunks carrying text (speed is measured only with 2+ chunks). */
  chunks?: number
}

/**
 * Reads the SSE body line by line; yields each `data:` event as parsed JSON.
 * `[DONE]` ends the stream. A broken line is skipped (the engine's comments).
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
        // A partial or non-JSON line: ignored.
      }
    }
  }
}

/** Streaming chat with the session; each chunk arrives via `onDelta`. */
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
    // An engine error after the stream started (the vLLM and transformers engines
    // send it the same way): not shown as a successful but empty response.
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
  // With neither text nor a finish reason, the stream was cut off (the engine crashed,
  // the connection dropped): an empty response does not count as success.
  if (!text && !reasoning && finishReason === null) {
    throw new ApiError(502, { code: 'inference_stream_incomplete', message: '', detail: {} })
  }
  return { text, reasoning, usage, ttftMs, totalMs: now() - started, finishReason, chunks }
}

/**
 * Decoding speed per stream (tokens/s); null if it cannot be measured.
 *
 * The time from the first chunk to the last is measured. If the response came
 * in one chunk (a short response; the transformers engine sends word by word)
 * this time is close to zero: 3 tokens showed "20.000 token/sn".
 */
export function decodeRate(result: ChatResult): number | null {
  const tokens = result.usage?.completion_tokens
  if (!tokens || tokens < 2 || result.ttftMs === null) return null
  if (result.chunks !== undefined && result.chunks < 2) return null
  const seconds = (result.totalMs - result.ttftMs) / 1000
  return seconds >= MIN_DECODE_SECONDS ? (tokens - 1) / seconds : null
}

/** A measurement interval shorter than this does not give a meaningful speed. */
const MIN_DECODE_SECONDS = 0.02

/** Context used by the last response (prompt + generated tokens); null if unknown. */
export function contextUsed(result: ChatResult | undefined): number | null {
  const usage = result?.usage
  if (!usage || typeof usage.prompt_tokens !== 'number') return null
  return usage.prompt_tokens + (usage.completion_tokens ?? 0)
}
