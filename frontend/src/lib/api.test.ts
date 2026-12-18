import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import i18n from '@/i18n'
import { en } from '@/i18n/en'
import { tr } from '@/i18n/tr'
import {
  ApiError,
  api,
  localizeApiError,
  openEventStream,
  STREAM_RETRY_BASE_MS,
  tokenStorage,
} from './api'

/** Fake class that records every EventSource created and its URL. */
class FakeEventSource {
  static instances: FakeEventSource[] = []
  readonly url: string
  closed = false
  onopen: (() => void) | null = null
  onerror: ((event: Event) => void) | null = null
  private listeners = new Map<string, Array<(event: Event) => void>>()

  constructor(url: string) {
    this.url = url
    FakeEventSource.instances.push(this)
  }

  addEventListener(type: string, listener: (event: Event) => void): void {
    this.listeners.set(type, [...(this.listeners.get(type) ?? []), listener])
  }

  close(): void {
    this.closed = true
  }

  /** A named event sent by the server (`event: <type>`). */
  emit(type: string, data: unknown): void {
    const event = new MessageEvent(type, { data: JSON.stringify(data) })
    this.listeners.get(type)?.forEach((listener) => listener(event))
    if (type === 'error') this.onerror?.(event)
  }

  /** Connection error: the browser sends a plain Event. */
  fail(): void {
    const event = new Event('error')
    this.listeners.get('error')?.forEach((listener) => listener(event))
    this.onerror?.(event)
  }
}

function ticketResponse(ticket: string): Response {
  return new Response(JSON.stringify({ ticket, expires_in: 60 }), {
    status: 201,
    headers: { 'Content-Type': 'application/json' },
  })
}

async function flush(): Promise<void> {
  // The fetch -> json -> EventSource chain takes a few microtasks.
  for (let i = 0; i < 5; i += 1) await Promise.resolve()
}

describe('openEventStream', () => {
  let fetchMock: ReturnType<typeof vi.fn>

  beforeEach(() => {
    vi.useFakeTimers()
    FakeEventSource.instances = []
    vi.stubGlobal('EventSource', FakeEventSource)
    let counter = 0
    fetchMock = vi.fn(async () => {
      counter += 1
      return ticketResponse(`bilet-${counter}`)
    })
    vi.stubGlobal('fetch', fetchMock)
    tokenStorage.set({ access_token: 'GIZLI-ERISIM-JWT', refresh_token: 'yenileme' })
  })

  afterEach(() => {
    tokenStorage.clear()
    vi.useRealTimers()
    vi.unstubAllGlobals()
  })

  it('connects with a single-use ticket instead of the JWT', async () => {
    const close = openEventStream('/v1/runs/abc/stream', {})
    await vi.waitFor(() => expect(FakeEventSource.instances).toHaveLength(1))

    const [url, init] = fetchMock.mock.calls[0] as [string, RequestInit]
    expect(url).toMatch(/\/v1\/stream-tickets$/)
    expect(init.method).toBe('POST')
    expect(JSON.parse(String(init.body))).toEqual({ path: '/v1/runs/abc/stream' })
    // The ticket request is authenticated with a header ...
    expect((init.headers as Record<string, string>).Authorization).toBe('Bearer GIZLI-ERISIM-JWT')
    // ... and the URL holds only the ticket, NOT the JWT.
    const streamUrl = FakeEventSource.instances[0].url
    expect(streamUrl).toContain('/v1/runs/abc/stream?ticket=bilet-1')
    expect(streamUrl).not.toContain('GIZLI-ERISIM-JWT')
    expect(streamUrl).not.toContain('token=')
    close()
  })

  it('if the connection drops it reconnects with a NEW ticket after a wait', async () => {
    const onError = vi.fn()
    const onOpen = vi.fn()
    const close = openEventStream('/v1/runs/abc/stream', { onError, onOpen })
    await vi.waitFor(() => expect(FakeEventSource.instances).toHaveLength(1))
    const first = FakeEventSource.instances[0]
    first.onopen?.()
    expect(onOpen).toHaveBeenCalledTimes(1)

    first.fail()
    expect(onError).toHaveBeenCalledTimes(1)
    expect(first.closed).toBe(true)
    // No new connection before the wait is over.
    await flush()
    expect(FakeEventSource.instances).toHaveLength(1)

    await vi.advanceTimersByTimeAsync(STREAM_RETRY_BASE_MS)
    await vi.waitFor(() => expect(FakeEventSource.instances).toHaveLength(2))
    expect(FakeEventSource.instances[1].url).toContain('ticket=bilet-2')
    expect(fetchMock).toHaveBeenCalledTimes(2)
    close()
  })

  it("the server's error event does not trigger a reconnect", async () => {
    const onEvent = vi.fn()
    const onError = vi.fn()
    const close = openEventStream('/v1/runs/abc/stream', { onEvent, onError })
    await vi.waitFor(() => expect(FakeEventSource.instances).toHaveLength(1))

    FakeEventSource.instances[0].emit('error', { message: 'egitim hatasi' })
    expect(onEvent).toHaveBeenCalledWith('error', { message: 'egitim hatasi' })
    expect(onError).not.toHaveBeenCalled()
    await vi.advanceTimersByTimeAsync(STREAM_RETRY_BASE_MS * 4)
    expect(FakeEventSource.instances).toHaveLength(1)
    expect(FakeEventSource.instances[0].closed).toBe(false)
    close()
  })

  it('does not retry without permission (403)', async () => {
    fetchMock.mockImplementation(
      async () =>
        new Response(JSON.stringify({ code: 'forbidden', message: 'yok', detail: {} }), {
          status: 403,
          headers: { 'Content-Type': 'application/json' },
        }),
    )
    const onError = vi.fn()
    const close = openEventStream('/v1/runs/abc/stream', { onError })
    await vi.waitFor(() => expect(onError).toHaveBeenCalledTimes(1))
    await vi.advanceTimersByTimeAsync(60_000)
    expect(fetchMock).toHaveBeenCalledTimes(1)
    expect(FakeEventSource.instances).toHaveLength(0)
    close()
  })

  it('does not reconnect after being closed', async () => {
    const close = openEventStream('/v1/runs/abc/stream', {})
    await vi.waitFor(() => expect(FakeEventSource.instances).toHaveLength(1))
    FakeEventSource.instances[0].fail()
    close()
    await vi.advanceTimersByTimeAsync(60_000)
    expect(FakeEventSource.instances).toHaveLength(1)
    expect(fetchMock).toHaveBeenCalledTimes(1)
  })
})

describe('server error code -> UI language', () => {
  afterEach(async () => {
    await i18n.changeLanguage('en')
    vi.unstubAllGlobals()
  })

  it('new server codes have a counterpart in both languages', () => {
    const errorsEn = en.errors as Record<string, string>
    const errorsTr = tr.errors as Record<string, string>
    for (const code of [
      'tokenization_preview_invalid',
      'job_still_active',
      'resume_already_active',
      'sweep_no_viable_trials',
      'template_not_trainable',
      'model_template_mismatch',
      'target_project_mismatch',
      'session_revoked',
      'refresh_race',
    ]) {
      expect(errorsEn[code], code).toBeTruthy()
      expect(errorsTr[code], code).toBeTruthy()
    }
  })

  it("gives the code's translation in the UI language; the server message is kept separately", async () => {
    const error = new ApiError(409, {
      code: 'job_still_active',
      message: "Is hala 'running' durumunda; devam ettirmek icin once bitmesini bekleyin.",
      detail: {},
    })
    expect(error.message).toBe(en.errors.job_still_active)
    expect(error.serverMessage).toContain('Is hala')

    await i18n.changeLanguage('tr')
    expect(localizeApiError('job_still_active', 'Is hala aktif.')).toBe(tr.errors.job_still_active)
  })

  it('disk threshold: adds the release delay when there is space being deleted soon', async () => {
    await i18n.changeLanguage('en')
    const withPending = localizeApiError('disk_threshold_exceeded', 'sunucu', {
      disk: { recently_deleted_bytes: 2 * 1024 ** 3 },
    })
    expect(withPending.startsWith(en.errors.disk_threshold_exceeded)).toBe(true)
    expect(withPending).toContain('2 GiB')
    expect(localizeApiError('disk_threshold_exceeded', 'sunucu', { disk: {} })).toBe(
      en.errors.disk_threshold_exceeded,
    )
  })

  it('fills the placeholders from detail; falls back to the server message if they cannot be filled', () => {
    const filled = localizeApiError('format_mismatch', 'sunucu', {
      dataset_format: 'preference',
      accepted: ['instruction', 'messages'],
    })
    expect(filled).toContain('preference')
    expect(filled).toContain('instruction, messages')
    expect(filled).not.toContain('{{')

    // Without the detail, a half sentence is not shown.
    expect(localizeApiError('format_mismatch', 'Sunucunun ozel mesaji.', {})).toBe(
      'Sunucunun ozel mesaji.',
    )
  })

  it("the server's specific message is kept for generic and unknown codes", () => {
    expect(localizeApiError('not_found', 'Taban model bulunamadi.')).toBe('Taban model bulunamadi.')
    expect(localizeApiError('validation_error', 'learning_rate cok buyuk.', {})).toBe(
      'learning_rate cok buyuk.',
    )
    expect(localizeApiError('yepyeni_kod', 'Yeni bir durum.')).toBe('Yeni bir durum.')
  })

  it('unexpected server error and schema validation in the UI language', () => {
    expect(localizeApiError('internal_error', 'Beklenmeyen bir hata olustu.')).toBe(
      en.errors.unknown,
    )
    expect(
      localizeApiError('validation_error', 'Gonderilen veri gecerli degil.', {
        errors: [
          { loc: ['body', 'config', 'learning_rate'], msg: 'x', type: 'y' },
          { loc: ['body', 'name'], msg: 'x', type: 'y' },
        ],
      }),
    ).toBe('The submitted data is not valid: config.learning_rate, name.')
  })

  it('a non-JSON error response uses the UI language instead of a fixed Turkish text', async () => {
    vi.stubGlobal(
      'fetch',
      vi.fn(async () => new Response('<html>502</html>', { status: 502 })),
    )
    const error = await api.get('/v1/x').catch((caught: unknown) => caught)
    expect(error).toBeInstanceOf(ApiError)
    expect((error as ApiError).code).toBe('http_502')
    expect((error as ApiError).message).toBe(en.errors.unknown)
    expect((error as ApiError).message).not.toMatch(/Beklenmeyen/)
  })
})

describe('session refresh: multiple tabs', () => {
  afterEach(() => {
    vi.unstubAllGlobals()
    tokenStorage.clear()
  })

  it("if another tab refreshed at the same time it continues with that tab's token (no sign-out)", async () => {
    tokenStorage.set({ access_token: 'eski-erisim', refresh_token: 'R1' })
    const seen: string[] = []
    vi.stubGlobal(
      'fetch',
      vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
        const url = String(input)
        const auth = (init?.headers as Record<string, string> | undefined)?.Authorization ?? ''
        seen.push(`${url} ${auth}`)
        if (url.endsWith('/v1/auth/refresh')) {
          // The other tab just rotated R1 and saved the new one.
          tokenStorage.set({ access_token: 'yeni-erisim', refresh_token: 'R2' })
          return new Response(
            JSON.stringify({ code: 'refresh_race', message: 'yarisma', detail: {} }),
            { status: 401, headers: { 'content-type': 'application/json' } },
          )
        }
        if (auth === 'Bearer yeni-erisim') {
          return new Response(JSON.stringify({ ok: true }), {
            status: 200,
            headers: { 'content-type': 'application/json' },
          })
        }
        return new Response(JSON.stringify({ code: 'session_revoked', message: 'x', detail: {} }), {
          status: 401,
          headers: { 'content-type': 'application/json' },
        })
      }),
    )
    await expect(api.get('/v1/projects')).resolves.toEqual({ ok: true })
    expect(tokenStorage.refresh).toBe('R2')
    expect(seen.at(-1)).toContain('Bearer yeni-erisim')
  })

  it('the session ends when the refresh is rejected and no other tab has a new token', async () => {
    tokenStorage.set({ access_token: 'eski-erisim', refresh_token: 'R1' })
    vi.stubGlobal(
      'fetch',
      vi.fn(
        async () =>
          new Response(JSON.stringify({ code: 'session_revoked', message: 'x', detail: {} }), {
            status: 401,
            headers: { 'content-type': 'application/json' },
          }),
      ),
    )
    await expect(api.get('/v1/projects')).rejects.toBeInstanceOf(ApiError)
    expect(tokenStorage.refresh).toBeNull()
  })
})
