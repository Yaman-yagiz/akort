/**
 * The browser demo: the real interface served from recorded API responses.
 *
 * The demo on the documentation website has no server. Its build answers every
 * `/api` request in the browser from responses recorded on a real install
 * (`scripts/demo_capture.py`): the dashboards, runs, measurements and model cards
 * are the platform's own output, nothing is generated here. Anything that would
 * start work (training, an upload, an export) is refused with `demo_read_only`,
 * so a button never shows progress that did not happen.
 *
 * A few POST endpoints only compute and change nothing (the memory preflight, the
 * capacity calculator, previews): their recorded answers are kept per request body.
 * The same form gives the recorded answer; a changed one says the calculation was
 * not recorded instead of showing an answer for other settings.
 *
 * The recorder is the other half: a capture build runs against a live install and
 * keeps every successful GET and calculation response, keyed the same way the demo
 * looks them up.
 */

export interface RecordedResponse {
  status: number
  body: unknown
}

export type Recording = Record<string, RecordedResponse>

/** Query parameters that change on every call (time windows); ignored in the key. */
const VOLATILE_PARAMS = new Set(['since', 'until', '_'])

/** POST endpoints that compute an answer and change nothing. */
const CALCULATIONS = new Set([
  '/v1/hardware/capacity',
  '/v1/hardware/compatibility',
  '/v1/training/preflight',
  '/v1/training/run-preview',
  '/v1/training/tokenization-preview',
  '/v1/training/sweeps/plan',
  '/v1/rag/chunk-preview',
])

/** JSON with sorted object keys: the same body always gives the same text. */
function canonical(value: unknown): unknown {
  if (Array.isArray(value)) return value.map(canonical)
  if (value !== null && typeof value === 'object') {
    return Object.fromEntries(
      Object.keys(value as Record<string, unknown>)
        .sort()
        .map((key) => [key, canonical((value as Record<string, unknown>)[key])]),
    )
  }
  return value
}

function bodyText(body: unknown): string {
  if (typeof body !== 'string' || body === '') return ''
  try {
    return JSON.stringify(canonical(JSON.parse(body)))
  } catch {
    return body
  }
}

/**
 * Key of a request: method, path below `/api`, and the sorted query string;
 * `?b=2&a=1` and `?a=1&b=2` are the same request. A calculation also carries its
 * body, with sorted keys.
 */
export function recordingKey(
  method: string,
  url: string,
  apiBase: string,
  body?: unknown,
): string | null {
  const parsed = new URL(url, 'http://demo.invalid')
  const base = apiBase.replace(/\/$/, '')
  if (!parsed.pathname.startsWith(`${base}/`)) return null
  const path = parsed.pathname.slice(base.length)
  const params = [...parsed.searchParams.entries()]
    .filter(([name]) => !VOLATILE_PARAMS.has(name))
    .sort(([a, x], [b, y]) => (a === b ? x.localeCompare(y) : a.localeCompare(b)))
  const query = new URLSearchParams(params).toString()
  const upper = method.toUpperCase()
  const key = `${upper} ${path}${query ? `?${query}` : ''}`
  return upper === 'POST' && CALCULATIONS.has(path) ? `${key} ${bodyText(body)}` : key
}

/** Is this key a request the recording keeps (a GET or a calculation)? */
function recordable(key: string): boolean {
  if (key.startsWith('GET ')) return true
  const path = key.slice('POST '.length).split(' ')[0].split('?')[0]
  return key.startsWith('POST ') && CALCULATIONS.has(path)
}

function json(status: number, body: unknown): Response {
  return new Response(status === 204 ? null : JSON.stringify(body), {
    status,
    headers: { 'Content-Type': 'application/json' },
  })
}

/** Requests the demo answers itself: signing in and out, and the session check. */
const DEMO_TOKEN = {
  access_token: 'demo',
  refresh_token: 'demo',
  token_type: 'bearer',
  expires_in: 86_400,
}

/**
 * Answers a request from the recording. GET falls back from the exact query to
 * the path alone (a list asked with other filters still shows the recorded page);
 * a write is refused with `demo_read_only`.
 */
export function demoResponse(
  recording: Recording,
  method: string,
  url: string,
  apiBase: string,
  body?: unknown,
): Response | null {
  const key = recordingKey(method, url, apiBase, body)
  if (key === null) return null
  const upper = method.toUpperCase()
  const path = key.slice(key.indexOf(' ') + 1).split(/[ ?]/)[0]
  if (upper === 'POST' && (path === '/v1/auth/login' || path === '/v1/auth/refresh')) {
    return json(200, DEMO_TOKEN)
  }
  if (upper === 'POST' && path === '/v1/auth/logout') return json(204, null)
  if (upper === 'GET') {
    const found = recording[key] ?? recording[`GET ${path}`]
    if (found) return json(found.status, found.body)
    return json(404, {
      code: 'demo_not_recorded',
      message: 'This was not part of the recorded demo.',
      detail: { path },
    })
  }
  if (upper === 'POST' && CALCULATIONS.has(path)) {
    const found = recording[key]
    if (found) return json(found.status, found.body)
    return json(404, {
      code: 'demo_not_recorded',
      message: 'This calculation was not recorded for the demo.',
      detail: { path },
    })
  }
  return json(403, {
    code: 'demo_read_only',
    message: 'The demo shows recorded results; nothing runs here.',
    detail: { method: upper, path },
  })
}

let installedKeys: string[] = []

/** Keys of the recording the demo serves (the tour looks up recorded ids in them). */
export function demoRecordingKeys(): string[] {
  return installedKeys
}

/** Serves `/api` from the recording; every other request goes to the network. */
export function installDemoFetch(recording: Recording, apiBase: string): void {
  installedKeys = Object.keys(recording)
  const network = window.fetch.bind(window)
  window.fetch = async (input: RequestInfo | URL, init?: RequestInit) => {
    const url = input instanceof Request ? input.url : String(input)
    const method = init?.method ?? (input instanceof Request ? input.method : 'GET')
    return demoResponse(recording, method, url, apiBase, init?.body) ?? network(input, init)
  }
}

declare global {
  interface Window {
    /** Capture builds: the responses recorded so far (scripts/demo_capture.py reads it). */
    __akortDemoRecording?: () => Recording
  }
}

/** Capture builds: passes every request through and keeps the successful GET and
 * calculation responses. */
export function installDemoRecorder(apiBase: string): void {
  const network = window.fetch.bind(window)
  const recorded: Recording = {}
  window.fetch = async (input: RequestInfo | URL, init?: RequestInit) => {
    const response = await network(input, init)
    const url = input instanceof Request ? input.url : String(input)
    const method = init?.method ?? (input instanceof Request ? input.method : 'GET')
    const key = recordingKey(method, url, apiBase, init?.body)
    const type = response.headers.get('content-type') ?? ''
    if (key && recordable(key) && response.ok && type.includes('application/json')) {
      try {
        recorded[key] = { status: response.status, body: await response.clone().json() }
      } catch {
        // A body that does not parse is not recorded; the demo answers 404 for it.
      }
    }
    return response
  }
  window.__akortDemoRecording = () => recorded
}
