import { afterEach, describe, expect, it, vi } from 'vitest'
import { en } from '@/i18n/en'
import { tr } from '@/i18n/tr'
import { demoResponse, installDemoRecorder, recordingKey, type Recording } from './demoApi'
import { resolveRoute, TOUR_STEPS } from './tourSteps'
import committed from './recording.json'

const RUN = '11111111-2222-3333-4444-555555555555'
const RECORDING: Recording = {
  'GET /v1/auth/me': { status: 200, body: { email: 'demo@akort.local' } },
  'GET /v1/datasets?limit=20&project_id=p1': { status: 200, body: { items: [1], total: 1 } },
  'GET /v1/datasets': { status: 200, body: { items: [], total: 0 } },
  [`GET /v1/training/jobs/${RUN}`]: { status: 200, body: { id: RUN } },
}

async function body(response: Response | null): Promise<{ status: number; json: unknown }> {
  expect(response).not.toBeNull()
  const status = response!.status
  return { status, json: status === 204 ? null : await response!.json() }
}

describe('demo API', () => {
  afterEach(() => vi.restoreAllMocks())

  it('keys a request by method, path and sorted query, ignoring time windows', () => {
    expect(recordingKey('get', '/api/v1/datasets?project_id=p1&limit=20', '/api')).toBe(
      'GET /v1/datasets?limit=20&project_id=p1',
    )
    expect(recordingKey('GET', '/api/v1/hardware/metrics?since=2026-12-20T10:00Z', '/api')).toBe(
      'GET /v1/hardware/metrics',
    )
    // Not an API request: left to the network.
    expect(recordingKey('GET', '/akort/demo/assets/index.js', '/api')).toBeNull()
  })

  it('answers recorded GETs, falls back to the path, and says what was not recorded', async () => {
    const exact = await body(
      demoResponse(RECORDING, 'GET', '/api/v1/datasets?project_id=p1&limit=20', '/api'),
    )
    expect(exact).toEqual({ status: 200, json: { items: [1], total: 1 } })
    const other = await body(demoResponse(RECORDING, 'GET', '/api/v1/datasets?offset=20', '/api'))
    expect(other.json).toEqual({ items: [], total: 0 })
    const missing = await body(demoResponse(RECORDING, 'GET', '/api/v1/audit-logs', '/api'))
    expect(missing.status).toBe(404)
    expect((missing.json as { code: string }).code).toBe('demo_not_recorded')
  })

  it('signs in as the demo user and refuses anything that would run', async () => {
    const login = await body(demoResponse(RECORDING, 'POST', '/api/v1/auth/login', '/api'))
    expect((login.json as { access_token: string }).access_token).toBe('demo')
    expect(
      (await body(demoResponse(RECORDING, 'POST', '/api/v1/auth/logout', '/api'))).status,
    ).toBe(204)
    for (const [method, url] of [
      ['POST', '/api/v1/training/jobs'],
      ['POST', '/api/v1/exports'],
      ['DELETE', '/api/v1/datasets/d1'],
      ['POST', '/api/v1/stream-tickets'],
    ]) {
      const refused = await body(demoResponse(RECORDING, method, url, '/api'))
      expect(refused.status).toBe(403)
      expect((refused.json as { code: string }).code).toBe('demo_read_only')
    }
  })

  it('answers a calculation only for the recorded body', async () => {
    const recording: Recording = {
      'POST /v1/training/preflight {"a":1,"b":{"c":2,"d":3}}': {
        status: 200,
        body: { zone: 'green' },
      },
    }
    // Same body with its keys in another order: the recorded answer.
    const same = await body(
      demoResponse(
        recording,
        'POST',
        '/api/v1/training/preflight',
        '/api',
        '{"b":{"d":3,"c":2},"a":1}',
      ),
    )
    expect(same).toEqual({ status: 200, json: { zone: 'green' } })
    // Other settings: no answer for them, and not someone else's.
    const other = await body(
      demoResponse(recording, 'POST', '/api/v1/training/preflight', '/api', '{"a":2}'),
    )
    expect(other.status).toBe(404)
    expect((other.json as { code: string }).code).toBe('demo_not_recorded')
  })

  it('records successful JSON GETs and calculations, under the same keys', async () => {
    const network = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input)
      if (url.includes('fail'))
        return new Response('{}', { status: 500, headers: { 'Content-Type': 'application/json' } })
      if (init?.method === 'POST')
        return new Response('{"ok":1}', {
          status: 201,
          headers: { 'Content-Type': 'application/json' },
        })
      return new Response(JSON.stringify({ url }), {
        status: 200,
        headers: { 'Content-Type': 'application/json' },
      })
    })
    vi.stubGlobal('fetch', network)
    installDemoRecorder('/api')
    await window.fetch('/api/v1/datasets?project_id=p1&limit=20')
    await window.fetch('/api/v1/fail')
    await window.fetch('/api/v1/exports', { method: 'POST', body: '{}' })
    await window.fetch('/api/v1/hardware/capacity', { method: 'POST', body: '{"y":1,"x":2}' })
    await window.fetch('/akort/demo/assets/index.js')
    expect(Object.keys(window.__akortDemoRecording!())).toEqual([
      'GET /v1/datasets?limit=20&project_id=p1',
      'POST /v1/hardware/capacity {"x":2,"y":1}',
    ])
    vi.unstubAllGlobals()
  })
})

describe('demo tour', () => {
  it('opens recorded ids and falls back to the list page', () => {
    const keys = Object.keys(RECORDING)
    expect(resolveRoute('/app/runs/:run', keys)).toBe(`/app/runs/${RUN}`)
    expect(resolveRoute('/app/exports?export=:export', keys)).toBe('/app/exports')
    expect(resolveRoute('/app/datasets', keys)).toBe('/app/datasets')
  })

  it('has a title and a text for every step in both languages', () => {
    for (const dictionary of [en, tr]) {
      const steps = (
        dictionary as unknown as {
          demo: { tour: Record<string, { title?: string; body?: string }> }
        }
      ).demo.tour
      for (const step of TOUR_STEPS) {
        expect(steps[step.id]?.title, `${step.id} title`).toBeTruthy()
        expect(steps[step.id]?.body, `${step.id} body`).toBeTruthy()
      }
    }
  })
})

describe('the committed recording', () => {
  const recording = committed as unknown as Recording
  const keys = Object.keys(recording)

  it('signs the demo user in and opens every tour step on a recorded record', () => {
    expect(recording['GET /v1/auth/me']?.status).toBe(200)
    for (const step of TOUR_STEPS) {
      const resolved = resolveRoute(step.route, keys)
      expect(resolved, step.id).not.toMatch(/:[a-z]/)
      // A step whose record is missing falls back to the list page, a shorter route.
      if (step.route.includes(':')) {
        expect(resolved.length, step.id).toBeGreaterThan(step.route.indexOf(':'))
      }
    }
  })

  it('holds a GGUF export with its quality report', () => {
    const exports = keys
      .filter((key) => /^GET \/v1\/exports\/[0-9a-f-]{36}$/.test(key))
      .map((key) => recording[key].body as { quality_json?: { quantizations?: object } })
    expect(
      exports.some((job) => Object.keys(job.quality_json?.quantizations ?? {}).length > 0),
    ).toBe(true)
  })

  it('answers the pre-filled training form with a recorded preflight', () => {
    expect(keys.some((key) => key.startsWith('POST /v1/training/preflight {'))).toBe(true)
  })
})
