import { afterEach, describe, expect, it, vi } from 'vitest'
import {
  accessSnippets,
  contextUsed,
  decodeRate,
  endpointUrl,
  readSse,
  remainingMinutes,
  streamChat,
} from './inference'

/** An SSE body that splits the chunks at the given boundaries (like a network). */
function sseResponse(chunks: string[]): Response {
  const encoder = new TextEncoder()
  const body = new ReadableStream<Uint8Array>({
    start(controller) {
      for (const chunk of chunks) controller.enqueue(encoder.encode(chunk))
      controller.close()
    },
  })
  return new Response(body, { status: 200, headers: { 'content-type': 'text/event-stream' } })
}

afterEach(() => vi.unstubAllGlobals())

describe('SSE reader', () => {
  it('joins lines split at a chunk boundary, stops at [DONE]', async () => {
    const events: unknown[] = []
    await readSse(
      sseResponse([
        'data: {"a"',
        ': 1}\n\n: yorum satiri\ndata: bozuk{\n\ndata: {"a": 2}\n',
        '\ndata: [DONE]\n\ndata: {"a": 3}\n\n',
      ]),
      (event) => events.push(event),
    )
    // A broken line and a comment are skipped; nothing after [DONE] is read.
    expect(events).toEqual([{ a: 1 }, { a: 2 }])
  })
})

describe('streaming chat', () => {
  it("accumulates the chunks; time to first token and usage from the engine's response", async () => {
    const calls: Array<{ url: string; body: Record<string, unknown> }> = []
    vi.stubGlobal(
      'fetch',
      vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
        calls.push({ url: String(input), body: JSON.parse(String(init?.body)) })
        return sseResponse([
          'data: {"choices":[{"delta":{"role":"assistant"}}]}\n\n',
          'data: {"choices":[{"delta":{"content":"Mer"}}]}\n\n',
          'data: {"choices":[{"delta":{"content":"haba"},"finish_reason":"stop"}]}\n\n',
          'data: {"choices":[],"usage":{"prompt_tokens":7,"completion_tokens":5}}\n\n',
          'data: [DONE]\n\n',
        ])
      }),
    )
    // now(): start, first content chunk, end of stream.
    const clock = [0, 120, 520]
    const deltas: string[] = []
    const result = await streamChat(
      'sess-1',
      [{ role: 'user', content: 'Selam' }],
      { max_tokens: 32, temperature: 0 },
      { onDelta: (text) => deltas.push(text), now: () => clock.shift() ?? 520 },
    )
    expect(calls[0]?.url).toBe('/api/v1/inference/sessions/sess-1/v1/chat/completions')
    expect(calls[0]?.body).toMatchObject({
      stream: true,
      stream_options: { include_usage: true },
      max_tokens: 32,
      messages: [{ role: 'user', content: 'Selam' }],
    })
    expect(deltas).toEqual(['Mer', 'Merhaba'])
    expect(result.text).toBe('Merhaba')
    expect(result.ttftMs).toBe(120)
    expect(result.usage).toEqual({ prompt_tokens: 7, completion_tokens: 5 })
    expect(result.finishReason).toBe('stop')
    // (5 - 1) tokens / (520 - 120) ms = 10 tokens/s
    expect(decodeRate(result)).toBeCloseTo(10)
  })

  it("reports the engine's error with its text (no platform code)", async () => {
    vi.stubGlobal(
      'fetch',
      vi.fn(
        async () =>
          new Response(JSON.stringify({ error: { message: 'max_tokens too large' } }), {
            status: 400,
            headers: { 'content-type': 'application/json' },
          }),
      ),
    )
    await expect(
      streamChat('s', [], { max_tokens: 1, temperature: 0 }, { onDelta: () => {} }),
    ).rejects.toMatchObject({ code: 'engine_error', message: 'max_tokens too large' })
  })
})

describe('stream errors and measurements', () => {
  const chat = (chunks: string[]) => {
    vi.stubGlobal(
      'fetch',
      vi.fn(async () => sseResponse(chunks)),
    )
    return streamChat('s', [], { max_tokens: 8, temperature: 0 }, { onDelta: () => {} })
  }

  it('an engine error inside the stream is an error, not a successful empty response', async () => {
    // Found in a live test: when the error came inside the stream, the response was
    // empty and looked "successful".
    await expect(
      chat([
        'data: {"choices":[{"delta":{"content":"Mer"}}]}\n\n',
        'data: {"error":{"message":"RuntimeError: motor coktu","type":"server_error","code":500}}\n\n',
        'data: [DONE]\n\n',
      ]),
    ).rejects.toMatchObject({
      code: 'engine_error',
      status: 500,
      message: 'RuntimeError: motor coktu',
    })
  })

  it('a stream that ends without text and without a finish was cut off', async () => {
    await expect(
      chat(['data: {"choices":[{"delta":{"role":"assistant","content":""}}]}\n\n']),
    ).rejects.toMatchObject({ code: 'inference_stream_incomplete', status: 502 })
  })

  it('no speed is measured for a response that arrives in one chunk (not 20,000 tokens/s for 3 tokens)', () => {
    const base = { text: 'Tamam', reasoning: '', finishReason: 'stop', ttftMs: 245 }
    const usage = { prompt_tokens: 12, completion_tokens: 3 }
    expect(decodeRate({ ...base, usage, totalMs: 245.1, chunks: 1 })).toBeNull()
    expect(decodeRate({ ...base, usage, totalMs: 250, chunks: 3 })).toBeNull()
    expect(decodeRate({ ...base, usage, totalMs: 445, chunks: 3 })).toBeCloseTo(10)
  })

  it('context usage is prompt + generated tokens', () => {
    const base = { text: '', reasoning: '', finishReason: 'stop', ttftMs: 1, totalMs: 2 }
    expect(contextUsed({ ...base, usage: { prompt_tokens: 900, completion_tokens: 100 } })).toBe(
      1000,
    )
    expect(contextUsed({ ...base, usage: null })).toBeNull()
    expect(contextUsed(undefined)).toBeNull()
  })

  it('the old vLLM error format is also read as an engine error', async () => {
    vi.stubGlobal(
      'fetch',
      vi.fn(
        async () =>
          new Response(
            JSON.stringify({
              object: 'error',
              message: "This model's maximum context length is 4096 tokens.",
              type: 'BadRequestError',
              code: 400,
            }),
            { status: 400, headers: { 'content-type': 'application/json' } },
          ),
      ),
    )
    await expect(
      streamChat('s', [], { max_tokens: 1, temperature: 0 }, { onDelta: () => {} }),
    ).rejects.toMatchObject({
      code: 'engine_error',
      status: 400,
      message: "This model's maximum context length is 4096 tokens.",
    })
  })
})

describe('access info', () => {
  it("base_url from the browser's address; the key is not written into the example", () => {
    const url = endpointUrl(
      { base_path: '/api/v1/inference/sessions/abc/v1' },
      'https://akort.ofis',
    )
    expect(url).toBe('https://akort.ofis/api/v1/inference/sessions/abc/v1')
    const { curl, python } = accessSnippets(url, 'qwen-test')
    expect(curl).toContain(`${url}/chat/completions`)
    expect(curl).toContain('$AKORT_API_TOKEN')
    expect(python).toContain('os.environ["AKORT_API_TOKEN"]')
    expect(python).toContain('model="qwen-test"')
  })

  it('remaining time in minutes; a past end gives 0, no end gives null', () => {
    const now = Date.parse('2026-10-01T10:00:00Z')
    expect(remainingMinutes('2026-10-01T10:30:20Z', now)).toBe(30)
    expect(remainingMinutes('2026-10-01T09:00:00Z', now)).toBe(0)
    expect(remainingMinutes(null, now)).toBeNull()
  })
})

describe('engine translation key', () => {
  it('an engine name with a dot (llama.cpp) maps to a translatable key', async () => {
    const { engineKey } = await import('./inference')
    const i18n = (await import('@/i18n')).default
    expect(i18n.t(`inference.engines.${engineKey('llama.cpp')}`)).toBe('llama.cpp')
    expect(engineKey('llama.cpp')).toBe('llama_cpp')
    expect(engineKey('tensorrt-llm')).toBe('tensorrt-llm')
  })
})
