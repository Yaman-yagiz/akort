import { describe, expect, it } from 'vitest'
import { ollamaName, usageCommands } from './exportUsage'
import { capacityVerdict, memoryZone } from './capacity'
import { needsDots } from '@/components/charts/MetricChart'

describe('export usage commands', () => {
  it('the Ollama target creates the model with a Modelfile', () => {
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

  it('the GGUF target writes the real file name into the llama.cpp command', () => {
    const commands = usageCommands({ target: 'gguf', files: ['model-Q4_K_M.gguf'] })
    expect(commands.map((item) => item.tool)).toEqual(['llamacpp', 'llamacpp', 'ollama'])
    expect(commands[0]!.command).toBe('llama-cli -m ./model-Q4_K_M.gguf -cnv')
  })

  it('the command opens a model file, not the importance matrix or a vision projector', () => {
    const files = [
      'LICENSE',
      'Akort-Model.imatrix.gguf',
      'mmproj-Akort-Model-F16.gguf',
      'Akort-Model-Q8_0.gguf',
      'Akort-Model-Q4_K_M.gguf',
    ]
    const [command] = usageCommands({ target: 'gguf', files })
    expect(command!.command).toBe('llama-cli -m ./Akort-Model-Q8_0.gguf -cnv')
    // Only the importance matrix: no model to run, no command.
    expect(usageCommands({ target: 'gguf', files: ['Akort-Model.imatrix.gguf'] })).toEqual([])
  })

  it('transformers and vLLM for a merged model', () => {
    const commands = usageCommands({ target: 'merged-safetensors', files: ['merged'] })
    expect(commands.map((item) => item.tool)).toEqual(['transformers', 'vllm'])
    expect(commands[0]!.language).toBe('python')
    expect(commands[0]!.command).toContain('from_pretrained("./merged")')
    expect(commands[1]!.command).toBe('vllm serve ./merged')
  })

  it('PEFT for an adapter; the base model is read from adapter_config', () => {
    const [command] = usageCommands({ target: 'adapter-only', files: ['adapter'] })
    expect(command!.command).toContain('AutoPeftModelForCausalLM.from_pretrained("./adapter")')
  })

  it('no file, no command (no invented file name is written)', () => {
    expect(usageCommands({ target: 'gguf', files: [] })).toEqual([])
    expect(usageCommands({ target: 'ollama-modelfile', files: ['model.gguf'] })).toEqual([])
    expect(usageCommands({ target: 'huggingface-hub', files: ['x'] })).toEqual([])
  })

  it("the model name follows Ollama's rules", () => {
    expect(ollamaName('Qwen 2.5 / SFT', 3)).toBe('qwen-2.5-sft:v3')
    expect(ollamaName(null, null)).toBe('model')
  })
})

describe('hardware: incompatibility is not exceeding capacity', () => {
  it('with a blocking issue the memory zone comes from the usage itself', () => {
    const verdict = capacityVerdict({
      zone: 'red',
      utilization: 0.029,
      blockers: [{ code: 'bnb', message: 'bitsandbytes yok', severity: 'error', detail: {} }],
    })
    expect(verdict).toEqual({ unsupported: true, zone: 'green' })
  })

  it("without a blocker the server's zone is used", () => {
    expect(capacityVerdict({ zone: 'yellow', utilization: 0.9, blockers: [] })).toEqual({
      unsupported: false,
      zone: 'yellow',
    })
    expect(memoryZone(1.2)).toBe('red')
    expect(memoryZone(0.86)).toBe('yellow')
  })
})

describe('chart: sparse series', () => {
  it('a sparse series (one evaluation every N steps) is drawn with points', () => {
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
