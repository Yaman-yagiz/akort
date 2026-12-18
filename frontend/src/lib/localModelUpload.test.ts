import { afterEach, describe, expect, it, vi } from 'vitest'
import { prepareSelection, uploadLocalModel } from './localModelUpload'

function file(name: string, size: number, relative?: string): File {
  const created = new File([new Uint8Array(size)], name)
  if (relative) Object.defineProperty(created, 'webkitRelativePath', { value: relative })
  return created
}

describe('yukleme secimi', () => {
  it('klasorde ust dizin atilir; pickle, .py ve gizli dosyalar listelenip atlanir', () => {
    const selection = prepareSelection([
      file('config.json', 10, 'qwen/config.json'),
      file('model.safetensors', 100, 'qwen/model.safetensors'),
      file('tokenizer.json', 20, 'qwen/tokenizer.json'),
      file('pytorch_model.bin', 100, 'qwen/pytorch_model.bin'),
      file('modeling_qwen.py', 5, 'qwen/modeling_qwen.py'),
      file('HEAD', 1, 'qwen/.git/HEAD'),
    ])
    expect(selection.format).toBe('hf')
    expect(selection.items.map((item) => item.path)).toEqual([
      'config.json',
      'model.safetensors',
      'tokenizer.json',
    ])
    expect(selection.skipped).toEqual(['pytorch_model.bin', 'modeling_qwen.py', '.git/HEAD'])
    expect(selection.totalBytes).toBe(130)
  })

  it('GGUF tek basina yuklenir; yanindakiler atlanir', () => {
    const selection = prepareSelection([
      file('model-Q4_K_M.gguf', 50, 'xiyan/model-Q4_K_M.gguf'),
      file('README.md', 3, 'xiyan/README.md'),
    ])
    expect(selection.format).toBe('gguf')
    expect(selection.items.map((item) => item.path)).toEqual(['model-Q4_K_M.gguf'])
    expect(selection.skipped).toEqual(['README.md'])
  })

  it('model olmayan secimin bicimi yoktur', () => {
    expect(prepareSelection([file('notlar.txt', 3)]).format).toBeNull()
  })
})

describe('parca parca yukleme', () => {
  afterEach(() => vi.unstubAllGlobals())

  it('parcalari sirayla gonderir, sunucunun bildirdigi konumdan surer, sonra tamamlar', async () => {
    const offsets: number[] = []
    let mismatchSent = false
    vi.stubGlobal(
      'fetch',
      vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
        const url = new URL(String(input), 'http://test')
        const reply = (status: number, body: unknown) =>
          new Response(JSON.stringify(body), {
            status,
            headers: { 'content-type': 'application/json' },
          })
        if (init?.method === 'POST' && url.pathname.endsWith('/local/uploads')) {
          return reply(201, {
            id: 'up-1',
            name: 'm',
            format: 'gguf',
            files: [{ path: 'm.gguf', size_bytes: 10, received_bytes: 0 }],
            chunk_bytes: 4,
            complete: false,
          })
        }
        if (init?.method === 'PUT') {
          const offset = Number(url.searchParams.get('offset'))
          offsets.push(offset)
          expect((init.headers as Record<string, string>)['Content-Type']).toBe(
            'application/octet-stream',
          )
          // Chunk two was lost in transit but written on the server: the client resumes at 8.
          if (offset === 4 && !mismatchSent) {
            mismatchSent = true
            return reply(409, {
              code: 'local_upload_offset_mismatch',
              message: 'konum',
              detail: { received_bytes: 8 },
            })
          }
          const size = (init.body as Blob).size
          return reply(200, { index: 0, received_bytes: offset + size })
        }
        if (init?.method === 'POST' && url.pathname.endsWith('/up-1/complete')) {
          return reply(200, { path: '/srv/models/uploads/m-up1/m.gguf', format: 'gguf' })
        }
        return reply(404, { code: 'not_found', message: 'yok', detail: {} })
      }),
    )
    const progress: number[] = []
    const done = await uploadLocalModel('m', prepareSelection([file('m.gguf', 10)]), {
      onProgress: (value) => progress.push(value.sentBytes),
    })

    expect(done.path).toBe('/srv/models/uploads/m-up1/m.gguf')
    expect(offsets).toEqual([0, 4, 8])
    expect(progress[progress.length - 1]).toBe(10)
  })
})
