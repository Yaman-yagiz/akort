import i18n from '@/i18n'
import { formatBytes } from '@/lib/format'
import type { ApiErrorBody, TokenResponse } from './types'

const BASE_URL = (import.meta.env.VITE_API_BASE_URL as string | undefined) ?? '/api'
const ACCESS_KEY = 'akort.access_token'
const REFRESH_KEY = 'akort.refresh_token'

/**
 * Genel kodlar: ayni kod cok farkli durumlarda doner ve sunucunun mesaji
 * ("Taban model bulunamadi.") genel bir ceviriden ("Kayit bulunamadi.")
 * daha cok sey soyler. Bunlarda sunucu mesaji korunur.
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

/** i18next'in kendi secenekleri; `detail` alanlari bunlarla carpismasin. */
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

/** `detail` icinden cevirinin yer tutucularini dolduracak duz degerler. */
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
 * Sunucu hata kodu -> arayuz dilindeki mesaj (`errors.<kod>`).
 *
 * Sunucu mesajlari ASCII Turkce'dir ve Ingilizce arayuzde de Turkce
 * gorunuyordu (BUG-ui-14). Kodun cevirisi varsa o kullanilir; cevirideki
 * yer tutucular `detail`'den doldurulur. Dolmayan bir yer tutucu kalirsa
 * (sunucu o alani gondermediyse) yarim cumle yerine sunucunun mesaji
 * gosterilir. Cevirisi olmayan kod ve genel kodlar sunucu mesajini korur.
 */
export function localizeApiError(
  code: string,
  serverMessage: string,
  detail: Record<string, unknown> = {},
): string {
  // Yakalanmamis sunucu hatasi: sunucunun metni genel ve Turkce.
  if (code === 'internal_error') return i18n.t('errors.unknown')
  // Sema dogrulamasi (FastAPI 422): hangi alanlarin gecersiz oldugu yazilir.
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
  // Yetki reddi (RBAC): eksik yetkinin adi arayuz dilinde.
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
 * Disk esigi asildiginda, yakinda silinen ama henuz iade edilmemis alan varsa
 * "birkac dakika sonra tekrar deneyin" notu. Nesne deposu silinen nesnelerin
 * alanini gecikmeyle iade eder; kullanici sildigi halde neden hala 507
 * aldigini bilemiyordu.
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
  /** Sunucunun kendi (cevrilmemis) mesaji; `message` arayuz dilindedir. */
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
        // Baska bir sekme ayni belirteci az once yeniledi (sunucu `refresh_race`
        // ya da `session_revoked` der): o sekmenin kaydettigi yeni belirtec kullanilir.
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
  /** Ikili yanit (zip): govde metin olarak cozulmeden Blob doner. */
  blob?: boolean
  /** Ham govde (model yukleme parcasi): JSON'a cevrilmeden gonderilir. */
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
    // Cikarim motorunun kendi (OpenAI bicimli) hatasi vekilden aynen gelir:
    // `{"error": {"message": ...}}` ya da eski vLLM bicimi
    // `{"object": "error", "message": ..., "code": 400}`. Platform kodu
    // yoktur; motorun metni korunur.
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
    // JSON olmayan yanit (proxy hata sayfasi, 502): arayuz dilinde genel mesaj.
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
 * Akisli POST (OpenAI uyumlu SSE): yanitin KENDISI doner, cagiran parcalari
 * geldikce okur. `request` govdeyi tamamen bekledigi icin akisa uymaz.
 * Kimlik kurali ayni: 401'de belirtec bir kez yenilenir.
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
  // Govde alabilir: yikici uclar onay metnini (`confirm_name`) bekler ve
  // bunu query string'e koymak, silinecek kaydin adini sunucu loglarina
  // ve tarayici gecmisine yazardi.
  delete: <T>(path: string, body?: unknown) => request<T>(path, { method: 'DELETE', body }),
  upload: <T>(path: string, formData: FormData, method: 'POST' | 'PUT' = 'POST') =>
    request<T>(path, { method, formData }),
  /** Ham bayt parcasi (PUT); yerel model yuklemesi. */
  putBytes: <T>(path: string, bytes: Blob, query?: RequestOptions['query'], signal?: AbortSignal) =>
    request<T>(path, { method: 'PUT', bytes, query, signal }),
  /** Kimlikli ikili indirme (rapor zip'i gibi). */
  blob: (path: string) => request<Blob>(path, { blob: true }),
}

/** Kisa omurlu, tek kullanimlik SSE bileti (`POST /v1/stream-tickets`). */
async function fetchStreamTicket(path: string): Promise<string> {
  const result = await request<{ ticket: string; expires_in: number }>('/v1/stream-tickets', {
    method: 'POST',
    body: { path },
  })
  return result.ticket
}

export const STREAM_RETRY_BASE_MS = 1000
export const STREAM_RETRY_MAX_MS = 30_000
/** Bu yanitlarda yeniden denemek anlamsizdir: oturum yok, yetki yok ya da akis yok. */
const STREAM_FATAL_STATUSES = new Set([401, 403, 404, 422])

/**
 * SSE akisi.
 *
 * EventSource baslik gonderemez. Eskiden erisim token'i (JWT) `?token=` ile
 * URL'ye yaziliyordu ve nginx erisim kaydina, tarayici gecmisine dusuyordu.
 * Simdi her baglantidan ONCE baslikla dogrulanmis bir istekle kisa omurlu,
 * TEK KULLANIMLIK bir bilet alinir; URL'de yalnizca o bulunur.
 *
 * Bilet tek kullanimlik oldugu icin tarayicinin kendi yeniden baglanmasi
 * (ayni URL) ise yaramaz: baglanti koparsa kaynak kapatilir ve YENI bir
 * biletle, ustel bekleyerek (1 sn .. 30 sn) yeniden baglanilir. Oturum,
 * yetki ya da akis yoksa (401/403/404/422) yeniden denenmez.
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
    // Baglanti hatasi da 'error' adiyla gelir; o bir sunucu olayi degildir.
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
    // Kosu: hukumden sonraki son-islem bitti (model versiyonu, retention, repro).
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
      // Sunucunun `event: error` olayi da onerror'u tetikler; baglanti
      // hatasi degildir, yeniden baglanma gerektirmez.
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
