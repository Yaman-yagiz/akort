import { describe, expect, it } from 'vitest'
import { readHead, splitRatiosValid } from './datasetFormats'
import {
  acceptsDataset,
  apiRoot,
  buildJobBody,
  newTrainingLink,
  prefillFromSearch,
  curlSnippet,
  groupTemplates,
  pythonSnippet,
  splitIssues,
  toPythonLiteral,
  type FixableIssue,
} from './trainingForm'

const issue = (code: string, severity: FixableIssue['severity']): FixableIssue => ({
  code,
  severity,
  message: code,
  field: null,
  detail: {},
})

describe('on-ucus sorunlari', () => {
  it('secilmemis alanlari hata degil eksik olarak ayirir', () => {
    const { missing, blocking, warnings, infos } = splitIssues([
      issue('dataset_required', 'error'),
      issue('base_model_required', 'error'),
      issue('bitsandbytes_unavailable', 'error'),
      issue('vram_tight', 'warning'),
      issue('queue_not_empty', 'info'),
    ])
    expect(missing.map((item) => item.code)).toEqual(['dataset_required', 'base_model_required'])
    expect(blocking.map((item) => item.code)).toEqual(['bitsandbytes_unavailable'])
    expect(warnings).toHaveLength(1)
    expect(infos).toHaveLength(1)
  })
})

describe('gorev gruplari', () => {
  it('sablonlari gorev ailesine gore sirali gruplar', () => {
    const groups = groupTemplates([
      { key: 'tabular-classification', task_type: 'tabular-classification', modality: 'tabular' },
      { key: 'evaluation-only', task_type: 'llm-sft', modality: 'text' },
      { key: 'llm-sft-lora', task_type: 'llm-sft', modality: 'text' },
      { key: 'text-classification', task_type: 'text-classification', modality: 'text' },
    ] as never)
    expect(groups.map(([group]) => group)).toEqual(['llm', 'text', 'tabular', 'evaluation'])
  })

  it('veri seti uyumu modalite ve formati birlikte ister', () => {
    const sft = { modality: 'text', accepted_formats: ['instruction', 'messages'] } as never
    expect(acceptsDataset(sft, { modality: 'text', dataset_format: 'messages' })).toBe(true)
    expect(acceptsDataset(sft, { modality: 'text', dataset_format: 'text-classification' })).toBe(
      false,
    )
    expect(acceptsDataset(sft, { modality: 'audio', dataset_format: 'messages' })).toBe(false)
  })
})

describe('Kodu al', () => {
  const body = buildJobBody({
    projectId: 'p1',
    name: "it's-a-run",
    templateKey: 'llm-sft-lora',
    config: { packing: false, neftune_noise_alpha: null, lora_r: 16 },
    versionId: 'v1',
    baseModelId: '',
    initFromVersionId: '',
    modelName: '',
    previewFingerprint: null,
  })
  const options = {
    apiRoot: 'http://localhost:8080/api',
    previewPending: true,
    tokenHint: 'token olusturun',
    previewHint: 'once onizleme',
  }

  it('bos secimleri null gonderir', () => {
    expect(body.base_model_id).toBeNull()
    expect(body.dataset_version_id).toBe('v1')
    // Without a priority the server's default applies (the field is not sent).
    expect('priority' in body).toBe(false)
  })

  it('oncelik verildiyse govdede', () => {
    const urgent = buildJobBody({
      projectId: 'p1',
      name: 'acil',
      templateKey: 'llm-sft-lora',
      config: {},
      versionId: 'v1',
      baseModelId: '',
      initFromVersionId: '',
      modelName: '',
      previewFingerprint: null,
      priority: 10,
    })
    expect(urgent.priority).toBe(10)
  })

  it('curl: token ortam degiskeninden, govde heredoc ile', () => {
    const snippet = curlSnippet(body, options)
    expect(snippet).toContain('Bearer $AKORT_TOKEN')
    expect(snippet).toContain("--data-binary @- <<'JSON'")
    // A name containing a single quote does not break the shell quoting.
    expect(snippet).toContain('"name": "it\'s-a-run"')
    expect(snippet).toContain('# once onizleme')
  })

  it('python: JSON degerleri Python literaline cevrilir', () => {
    const snippet = pythonSnippet(body, options)
    expect(snippet).toContain('os.environ["AKORT_TOKEN"]')
    expect(snippet).toContain('"packing": False')
    expect(snippet).toContain('"neftune_noise_alpha": None')
    expect(snippet).toContain('/v1/training/tokenization-preview')
  })

  it('literal donusumu', () => {
    expect(toPythonLiteral({ a: [true, null, 1.5, 'x'] })).toBe(
      '{\n    "a": [\n        True,\n        None,\n        1.5,\n        "x",\n    ],\n}',
    )
    expect(toPythonLiteral([])).toBe('[]')
  })

  it('goreli API kokunu sayfanin kokenine ekler', () => {
    expect(apiRoot('/api', 'http://localhost:8080')).toBe('http://localhost:8080/api')
    expect(apiRoot('https://akort.example/api/')).toBe('https://akort.example/api')
  })
})

describe('veri seti formati yardimcilari', () => {
  it('buyuk dosyada yarim kalan son satiri atar', async () => {
    const text = '{"a": 1}\n{"a": 2}\n{"a": 3}'
    const head = await readHead(new Blob([text]), 12)
    expect(head).toBe('{"a": 1}')
    expect(await readHead(new Blob([text]), 1000)).toBe(text)
  })

  it('split oranlarinin toplami 1 olmali', () => {
    expect(splitRatiosValid(0.8, 0.1, 0.1)).toBe(true)
    expect(splitRatiosValid(0.7, 0.2, 0.1)).toBe(true)
    expect(splitRatiosValid(0.9, 0.1, 0.1)).toBe(false)
    expect(splitRatiosValid(1.2, -0.1, -0.1)).toBe(false)
  })
})

describe('Donanim sayfasindan on doldurma', () => {
  it('baglanti ve okuma ayni alanlari tasir; bilinmeyen alan alinmaz', () => {
    const link = newTrainingLink('m1', { lora_r: 8, optim: 'paged_adamw_8bit', bf16: true })
    const params = new URLSearchParams(link.split('?')[1])
    expect(prefillFromSearch(params)).toEqual({
      templateKey: 'llm-sft-lora',
      baseModelId: 'm1',
      config: { lora_r: 8, optim: 'paged_adamw_8bit', bf16: true },
    })
    const tampered = new URLSearchParams({
      template: 'llm-sft-lora',
      config: JSON.stringify({ lora_r: 8, shell: 'rm -rf /', target_modules: ['x'] }),
    })
    expect(prefillFromSearch(tampered).config).toEqual({ lora_r: 8 })
    expect(prefillFromSearch(new URLSearchParams({ config: '{bozuk' })).config).toEqual({})
  })
})
