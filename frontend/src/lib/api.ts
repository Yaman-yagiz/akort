import i18n from '@/i18n'
import { formatBytes } from '@/lib/format'
import type { ApiErrorBody, TokenResponse } from './types'

const BASE_URL = (import.meta.env.VITE_API_BASE_URL as string | undefined) ?? '/api'
const ACCESS_KEY = 'akort.access_token'
const REFRESH_KEY = 'akort.refresh_token'

/**
 * Generic codes: the same code comes back in very different situations, and the
 * server's message ("Taban model bulunamadi.") says more than a generic
 * translation ("Kayit bulunamadi."). For these, the server message is kept.
 */
const GENERIC_CODES = new Set([
  'app_error',
  'conflict',
  'forbidden',
  'not_found',
  'precondition_failed',
  'rate_limited',
  'resource_exhausted',
  'unauthenticated',
  'validation_error',
])

/** i18next's own options; `detail` fields must not collide with them. */
const RESERVED_OPTIONS = new Set([
  'count',
  'context',
  'defaultValue',
  'lng',
  'lngs',
  'ns',
  'ordinal',
  'replace',
  'returnObjects',
  'interpolation',
])

/** Plain values from `detail` that fill the translation's placeholders. */
function interpolationValues(detail: Record<string, unknown>): Record<string, string> {
  const values: Record<string, string> = {}
  for (const [key, value] of Object.entries(detail)) {
    if (RESERVED_OPTIONS.has(key)) continue
    if (typeof value === 'string' || typeof value === 'number' || typeof value === 'boolean') {
      values[key] = String(value)
    } else if (
      Array.isArray(value) &&
      value.every((item) => ['string', 'number', 'boolean'].includes(typeof item))
    ) {
      values[key] = value.join(', ')
    }
  }
  return values
}

/**
 * Server error code -> message in the UI language (`errors.<code>`).
 *
 * Server messages are ASCII Turkish and showed up in Turkish in the English
 * UI too (BUG-ui-14). If the code has a translation, it is used; placeholders
 * in the translation are filled from `detail`. If a placeholder stays unfilled
 * (the server did not send that field), the server's message is shown instead
 * of a half sentence. Codes without a translation and generic codes keep the
 * server message.
 */
export function localizeApiError(
  code: string,
  serverMessage: string,
  detail: Record<string, unknown> = {},
): string {
  // Unhandled server error: the server's text is generic and in Turkish.
  if (code === 'internal_error') return i18n.t('errors.unknown')
  // Schema validation (FastAPI 422): lists which fields are invalid.
  if (code === 'validation_error' && Array.isArray(detail.errors)) {
    const fields = [
      ...new Set(
        (detail.errors as Array<{ loc?: unknown }>)
          .map((error) => (Array.isArray(error.loc) ? error.loc : []))
          .map((loc) => loc.filter((part) => part !== 'body' && part !== 'query').join('.'))
          .filter(Boolean),
      ),
    ]
    return fields.length > 0
      ? i18n.t('errors.validationFields', { fields: fields.join(', ') })
      : i18n.t('errors.validation_error')
  }
  if (GENERIC_CODES.has(code)) return serverMessage || i18n.t('errors.unknown')
  // Permission denied (RBAC): the missing permission's name in the UI language.
  if (code === 'permission_denied' && typeof detail.permission === 'string') {
    const permissionLabel = `permissions.${detail.permission.replace(':', '.')}`
    return i18n.t('errors.permission_denied', {
      permission: i18n.exists(permissionLabel)
        ? i18n.t(permissionLabel as never)
        : detail.permission,
    })
  }
  const key = `errors.${code}`
  if (!code || !i18n.exists(key)) return serverMessage || i18n.t('errors.unknown')
  const text = String(i18n.t(key as never, interpolationValues(detail) as never))
  const localized = /\{\{\s*[\w.]+\s*\}\}/.test(text) ? serverMessage || text : text
  return localized + releasePendingHint(code, detail)
}

/**
 * When the disk threshold is exceeded and there is recently deleted space not yet
 * reclaimed, a "try again in a few minutes" note. The object store reclaims the
 * space of deleted objects with a delay; users could not tell why they still got
 * a 507 after deleting.
 */
function releasePendingHint(code: string, detail: Record<string, unknown>): string {
  if (code !== 'disk_threshold_exceeded') return ''
  const disk = detail.disk as { recently_deleted_bytes?: unknown } | undefined
  const pending = Number(disk?.recently_deleted_bytes ?? 0)
  if (!Number.isFinite(pending) || pending <= 0) return ''
  return ' ' + i18n.t('errors.diskReleasePending', { size: formatBytes(pending) })
}

export class ApiError extends Error {
  readonly status: number
  readonly code: string
  readonly detail: Record<string, unknown>
  readonly requestId?: string | null
  /** The server's own (untranslated) message; `message` is in the UI language. */
  readonly serverMessage: string

  constructor(status: number, body: ApiErrorBody) {
    const detail = body.detail ?? {}
    super(localizeApiError(body.code, body.message, detail))
    this.name = 'ApiError'
    this.status = status
    this.code = body.code
    this.detail = detail
    this.requestId = body.request_id
    this.serverMessage = body.message
  }
}

export const tokenStorage = {
  get access(): string | null {
    return localStorage.getItem(ACCESS_KEY)
  },
  get refresh(): string | null {
    return localStorage.getItem(REFRESH_KEY)
  },
  set(tokens: { access_token: string; refresh_token: string }) {
    localStorage.setItem(ACCESS_KEY, tokens.access_token)
    localStorage.setItem(REFRESH_KEY, tokens.refresh_token)
  },
  clear() {
    localStorage.removeItem(ACCESS_KEY)
    localStorage.removeItem(REFRESH_KEY)
  },
}

type Listener = () => void
const unauthorizedListeners = new Set<Listener>()

export function onUnauthorized(listener: Listener): () => void {
  unauthorizedListeners.add(listener)
  return () => unauthorizedListeners.delete(listener)
}

let refreshPromise: Promise<boolean> | null = null

async function refreshTokens(): Promise<boolean> {
  const refresh = tokenStorage.refresh
  if (!refresh) return false
  if (!refreshPromise) {
    refreshPromise = (async () => {
      try {
        const response = await fetch(`${BASE_URL}/v1/auth/refresh`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ refresh_token: refresh }),
        })
        // Another tab just refreshed the same token (the server says `refresh_race`
        // or `session_revoked`): the new token saved by that tab is used.
        if (!response.ok) return Boolean(tokenStorage.refresh && tokenStorage.refresh !== refresh)
        const data = (await response.json()) as TokenResponse
        tokenStorage.set(data)
        return true
      } catch {
        return false
      } finally {
        refreshPromise = null
      }
    })()
  }
  return refreshPromise
}

export interface RequestOptions {
  method?: string
  body?: unknown
  query?: Record<string, string | number | boolean | string[] | undefined | null>
  signal?: AbortSignal
  formData?: FormData
  skipAuth?: boolean
  /** Binary response (zip): returns a Blob without decoding the body as text. */
  blob?: boolean
  /** Raw body (model upload chunk): sent without converting to JSON. */
  bytes?: Blob
}

function buildUrl(path: string, query?: RequestOptions['query']): string {
  const url = `${BASE_URL}${path}`
  if (!query) return url
  const params = new URLSearchParams()
  for (const [key, value] of Object.entries(query)) {
    if (value === undefined || value === null || value === '') continue
    if (Array.isArray(value)) {
      value.forEach((item) => params.append(key, String(item)))
    } else {
      params.set(key, String(value))
    }
  }
  const queryString = params.toString()
  return queryString ? `${url}?${queryString}` : url
}

async function parseError(response: Response): Promise<ApiError> {
  let body: ApiErrorBody
  try {
    const raw = (await response.json()) as ApiErrorBody & {
      error?: { message?: unknown }
      object?: unknown
    }
    // The inference engine's own (OpenAI-style) error comes through the proxy as is:
    // `{"error": {"message": ...}}` or the old vLLM form
    // `{"object": "error", "message": ..., "code": 400}`. There is no platform
    // code; the engine's text is kept.
    const engineMessage =
      typeof raw.code !== 'string' && raw.error
        ? raw.error.message
        : raw.object === 'error'
          ? raw.message
          : undefined
    body =
      engineMessage !== undefined
        ? {
            code: 'engine_error',
            message: String(engineMessage ?? response.statusText),
            detail: { status: response.status },
          }
        : raw
  } catch {
    // Non-JSON response (proxy error page, 502): a generic message in the UI language.
    body = {
      code: `http_${response.status}`,
      message: response.statusText || i18n.t('errors.unknown'),
      detail: {},
    }
  }
  return new ApiError(response.status, body)
}

export async function request<T>(path: string, options: RequestOptions = {}): Promise<T> {
  const { method = 'GET', body, query, signal, formData, skipAuth, blob, bytes } = options

  const execute = async (): Promise<Response> => {
    const headers: Record<string, string> = {}
    if (bytes) headers['Content-Type'] = 'application/octet-stream'
    else if (!formData) headers['Content-Type'] = 'application/json'
    const token = tokenStorage.access
    if (token && !skipAuth) headers.Authorization = `Bearer ${token}`
    return fetch(buildUrl(path, query), {
      method,
      headers,
      body: bytes ?? formData ?? (body === undefined ? undefined : JSON.stringify(body)),
      signal,
    })
  }

  let response = await execute()
  if (response.status === 401 && !skipAuth) {
    const refreshed = await refreshTokens()
    if (refreshed) {
      response = await execute()
    } else {
      tokenStorage.clear()
      unauthorizedListeners.forEach((listener) => listener())
      throw await parseError(response)
    }
  }

  if (!response.ok) throw await parseError(response)
  if (response.status === 204) return undefined as T
  if (blob) return (await response.blob()) as unknown as T
  const contentType = response.headers.get('content-type') ?? ''
  if (!contentType.includes('application/json')) return (await response.text()) as unknown as T
  return (await response.json()) as T
}

/**
 * Streaming POST (OpenAI-compatible SSE): returns the response ITSELF; the caller
 * reads the chunks as they arrive. `request` waits for the whole body, so it does
 * not fit streaming. Same auth rule: on 401 the token is refreshed once.
 */
export async function postStream(
  path: string,
  body: unknown,
  signal?: AbortSignal,
): Promise<Response> {
  const execute = (): Promise<Response> => {
    const headers: Record<string, string> = { 'Content-Type': 'application/json' }
    const token = tokenStorage.access
    if (token) headers.Authorization = `Bearer ${token}`
    return fetch(buildUrl(path), {
      method: 'POST',
      headers,
      body: JSON.stringify(body),
      signal,
    })
  }
  let response = await execute()
  if (response.status === 401) {
    if (await refreshTokens()) {
      response = await execute()
    } else {
      tokenStorage.clear()
      unauthorizedListeners.forEach((listener) => listener())
      throw await parseError(response)
    }
  }
  if (!response.ok) throw await parseError(response)
  return response
}

export const api = {
  get: <T>(path: string, query?: RequestOptions['query'], signal?: AbortSignal) =>
    request<T>(path, { query, signal }),
  post: <T>(path: string, body?: unknown, query?: RequestOptions['query']) =>
    request<T>(path, { method: 'POST', body, query }),
  put: <T>(path: string, body?: unknown) => request<T>(path, { method: 'PUT', body }),
  patch: <T>(path: string, body?: unknown) => request<T>(path, { method: 'PATCH', body }),
  // May take a body: destructive endpoints expect the confirmation text
  // (`confirm_name`), and putting it in the query string would write the name of
  // the record being deleted to the server logs and the browser history.
  delete: <T>(path: string, body?: unknown) => request<T>(path, { method: 'DELETE', body }),
  upload: <T>(path: string, formData: FormData, method: 'POST' | 'PUT' = 'POST') =>
    request<T>(path, { method, formData }),
  /** Raw byte chunk (PUT); local model upload. */
  putBytes: <T>(path: string, bytes: Blob, query?: RequestOptions['query'], signal?: AbortSignal) =>
    request<T>(path, { method: 'PUT', bytes, query, signal }),
  /** Authenticated binary download (such as the report zip). */
  blob: (path: string) => request<Blob>(path, { blob: true }),
}

/** Short-lived, single-use SSE ticket (`POST /v1/stream-tickets`). */
async function fetchStreamTicket(path: string): Promise<string> {
  const result = await request<{ ticket: string; expires_in: number }>('/v1/stream-tickets', {
    method: 'POST',
    body: { path },
  })
  return result.ticket
}

export const STREAM_RETRY_BASE_MS = 1000
export const STREAM_RETRY_MAX_MS = 30_000
/** Retrying is pointless on these responses: no session, no permission, or no stream. */
const STREAM_FATAL_STATUSES = new Set([401, 403, 404, 422])

/**
 * SSE stream.
 *
 * EventSource cannot send headers. The access token (JWT) used to be written
 * into the URL with `?token=` and ended up in the nginx access log and the
 * browser history. Now, BEFORE every connection, a short-lived, SINGLE-USE
 * ticket is taken with a header-authenticated request; only that is in the URL.
 *
 * Because the ticket is single-use, the browser's own reconnect (same URL)
 * is useless: if the connection drops, the source is closed and it reconnects
 * with a NEW ticket, with exponential backoff (1 s .. 30 s). Without a session,
 * permission or stream (401/403/404/422) it does not retry.
 */
export function openEventStream(
  path: string,
  handlers: {
    onEvent?: (type: string, data: unknown) => void
    onError?: (error: Event) => void
    onOpen?: () => void
  },
  eventTypes: string[] = [],
): () => void {
  let closed = false
  let source: EventSource | null = null
  let timer: ReturnType<typeof setTimeout> | null = null
  let attempt = 0

  const handle = (type: string) => (event: Event) => {
    // A connection error also arrives named 'error'; it is not a server event.
    if (!(event instanceof MessageEvent)) return
    try {
      handlers.onEvent?.(type, JSON.parse(event.data))
    } catch {
      handlers.onEvent?.(type, event.data)
    }
  }

  const registered = new Set([
    'message',
    'progress',
    'metric',
    'checkpoint',
    'stage',
    'log',
    'telemetry',
    'warning',
    'error',
    'status',
    'sample_generation',
    // Run: post-processing after the verdict finished (model version, retention, repro).
    'post_processed',
    'system_state',
    ...eventTypes,
  ])

  const scheduleReconnect = () => {
    if (closed) return
    const delay = Math.min(STREAM_RETRY_MAX_MS, STREAM_RETRY_BASE_MS * 2 ** attempt)
    attempt += 1
    timer = setTimeout(() => {
      timer = null
      void connect()
    }, delay)
  }

  const connect = async (): Promise<void> => {
    let ticket: string
    try {
      ticket = await fetchStreamTicket(path)
    } catch (error) {
      if (closed) return
      handlers.onError?.(new Event('error'))
      if (error instanceof ApiError && STREAM_FATAL_STATUSES.has(error.status)) return
      scheduleReconnect()
      return
    }
    if (closed) return
    const current = new EventSource(`${BASE_URL}${path}?ticket=${encodeURIComponent(ticket)}`)
    source = current
    registered.forEach((type) => current.addEventListener(type, handle(type)))
    current.onopen = () => {
      attempt = 0
      handlers.onOpen?.()
    }
    current.onerror = (event) => {
      // The server's `event: error` event also triggers onerror; it is not a
      // connection error and does not need a reconnect.
      if (event instanceof MessageEvent) return
      handlers.onError?.(event)
      current.close()
      if (source === current) source = null
      scheduleReconnect()
    }
  }

  void connect()

  return () => {
    closed = true
    if (timer !== null) clearTimeout(timer)
    timer = null
    source?.close()
    source = null
  }
}

export { BASE_URL }
