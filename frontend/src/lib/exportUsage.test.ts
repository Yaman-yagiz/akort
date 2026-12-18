import { describe, expect, it } from 'vitest'
import { ollamaName, usageCommands } from './exportUsage'
import { capacityVerdict, memoryZone } from './capacity'
import { needsDots } from '@/components/charts/MetricChart'

describe('disa aktarim kullanim komutlari', () => {
  it('Ollama hedefi Modelfile ile model olusturur', () => {
    const commands = usageCommands({
      target: 'ollama-modelfile',
      files: ['model-Q4_K_M.gguf', 'Modelfile'],
      modelName: 'Log Sınıflandırıcı',
      versionNo: 2,
    })
    expect(commands).toHaveLength(1)
    expect(commands[0]!.tool).toBe('ollama')
    expect(commands[0]!.command).toContain('ollama create log-siniflandirici:v2 -f Modelfile')
    expect(commands[0]!.command).toContain('ollama run log-siniflandirici:v2')
  })

  it('GGUF hedefi gercek dosya adini llama.cpp komutuna yazar', () => {
    const commands = usageCommands({ target: 'gguf', files: ['model-Q4_K_M.gguf'] })
    expect(commands.map((item) => item.tool)).toEqual(['llamacpp', 'llamacpp', 'ollama'])
    expect(commands[0]!.command).toBe('llama-cli -m ./model-Q4_K_M.gguf -cnv')
  })

  it('birlestirilmis model icin transformers ve vLLM', () => {
    const commands = usageCommands({ target: 'merged-safetensors', files: ['merged'] })
    expect(commands.map((item) => item.tool)).toEqual(['transformers', 'vllm'])
    expect(commands[0]!.language).toBe('python')
    expect(commands[0]!.command).toContain('from_pretrained("./merged")')
    expect(commands[1]!.command).toBe('vllm serve ./merged')
  })

  it('adapter icin PEFT; taban model adapter_config dan okunur', () => {
    const [command] = usageCommands({ target: 'adapter-only', files: ['adapter'] })
    expect(command!.command).toContain('AutoPeftModelForCausalLM.from_pretrained("./adapter")')
  })

  it('dosya yoksa komut da yoktur (uydurma dosya adi yazilmaz)', () => {
    expect(usageCommands({ target: 'gguf', files: [] })).toEqual([])
    expect(usageCommands({ target: 'ollama-modelfile', files: ['model.gguf'] })).toEqual([])
    expect(usageCommands({ target: 'huggingface-hub', files: ['x'] })).toEqual([])
  })

  it('model adi Ollama kurallarina uyar', () => {
    expect(ollamaName('Qwen 2.5 / SFT', 3)).toBe('qwen-2.5-sft:v3')
    expect(ollamaName(null, null)).toBe('model')
  })
})

describe('donanim: uyumsuzluk kapasite asimi degildir', () => {
  it('engelleyici sorun varsa bellek bolgesi dolulugun kendisinden gelir', () => {
    const verdict = capacityVerdict({
      zone: 'red',
      utilization: 0.029,
      blockers: [{ code: 'bnb', message: 'bitsandbytes yok', severity: 'error', detail: {} }],
    })
    expect(verdict).toEqual({ unsupported: true, zone: 'green' })
  })

  it('engel yoksa sunucunun bolgesi kullanilir', () => {
    expect(capacityVerdict({ zone: 'yellow', utilization: 0.9, blockers: [] })).toEqual({
      unsupported: false,
      zone: 'yellow',
    })
    expect(memoryZone(1.2)).toBe('red')
    expect(memoryZone(0.86)).toBe('yellow')
  })
})

describe('grafik: seyrek seriler', () => {
  it('seyrek seri (her N adimda bir degerlendirme) nokta ile cizilir', () => {
    expect(needsDots({ key: 'a', label: 'a', points: [{ step: 8, value: 0.4 }] })).toBe(true)
    // Drawing a smooth curve between three measurements made up unmeasured in-between values.
    expect(
      needsDots({
        key: 'b',
        label: 'b',
        points: [50, 100, 150].map((step) => ({ step, value: step })),
      }),
    ).toBe(true)
    expect(
      needsDots({
        key: 'c',
        label: 'c',
        points: Array.from({ length: 150 }, (_, step) => ({ step, value: step })),
      }),
    ).toBe(false)
  })
})
