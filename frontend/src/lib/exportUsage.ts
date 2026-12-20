/**
 * "What do I do next" commands for the exported output (the HF Hub "Use this
 * model -> Local Apps" pattern).
 *
 * Commands are built from REAL file names (the export's artifact list); no
 * file, no command. No secret/token value is written.
 */

export type UsageTool = 'ollama' | 'llamacpp' | 'transformers' | 'peft' | 'vllm' | 'archive'

export interface UsageCommand {
  tool: UsageTool
  /** Short description of the command: the tool name (a product name, not translated). */
  label: string
  command: string
  language: 'shell' | 'python'
}

export interface UsageInput {
  target: string
  /** Artifact names (file or folder name). */
  files: string[]
  modelName?: string | null
  versionNo?: number | null
}

const TOOL_LABELS: Record<UsageTool, string> = {
  ollama: 'Ollama',
  llamacpp: 'llama.cpp',
  transformers: 'Transformers',
  peft: 'PEFT',
  vllm: 'vLLM',
  archive: 'unzip',
}

/** Ollama model name: lower case, [a-z0-9._-], version tag `:vN`. */
export function ollamaName(modelName?: string | null, versionNo?: number | null): string {
  const base =
    (modelName ?? 'model')
      .replace(/\u0131/g, 'i')
      .normalize('NFD')
      .replace(/\p{Mn}/gu, '')
      .toLowerCase()
      .replace(/[^a-z0-9._-]+/g, '-')
      .replace(/^-+|-+$/g, '') || 'model'
  return versionNo ? `${base}:v${versionNo}` : base
}

function quote(path: string): string {
  return /^[\w./-]+$/.test(path) ? path : `"${path.replace(/"/g, '\\"')}"`
}

function command(tool: UsageTool, text: string, language: 'shell' | 'python' = 'shell') {
  return { tool, label: TOOL_LABELS[tool], command: text, language }
}

export function usageCommands(input: UsageInput): UsageCommand[] {
  const name = ollamaName(input.modelName, input.versionNo)
  // A model file: the importance matrix (`*.imatrix.gguf`) and a vision projector
  // (`mmproj*`) are GGUF files too, but llama.cpp cannot run them as the model.
  const gguf = input.files.find((file) => {
    const name = file.toLowerCase()
    return name.endsWith('.gguf') && !name.endsWith('.imatrix.gguf') && !name.startsWith('mmproj')
  })
  const zip = input.files.find((file) => file.toLowerCase().endsWith('.zip'))
  const folder = (fallback: string) =>
    input.files.find((file) => !file.includes('.') && file !== 'Modelfile') ?? fallback

  switch (input.target) {
    case 'ollama-modelfile':
      if (!input.files.includes('Modelfile')) return []
      return [command('ollama', `ollama create ${name} -f Modelfile\nollama run ${name}`)]
    case 'gguf': {
      if (!gguf) return []
      const file = `./${gguf}`
      return [
        command('llamacpp', `llama-cli -m ${quote(file)} -cnv`),
        command('llamacpp', `llama-server -m ${quote(file)} --port 8080`),
        command(
          'ollama',
          `printf 'FROM ${file}\\n' > Modelfile\nollama create ${name} -f Modelfile\nollama run ${name}`,
        ),
      ]
    }
    case 'merged-safetensors':
    case 'vllm-ready': {
      const dir = `./${folder('merged')}`
      const python = [
        'from transformers import AutoModelForCausalLM, AutoTokenizer',
        `tokenizer = AutoTokenizer.from_pretrained("${dir}")`,
        `model = AutoModelForCausalLM.from_pretrained("${dir}")`,
      ].join('\n')
      return [
        command('transformers', python, 'python'),
        command('vllm', `vllm serve ${quote(dir)}`),
      ]
    }
    case 'adapter-only': {
      const dir = `./${folder('adapter')}`
      // The base model is read from adapter_config.json; it is not written by hand.
      const python = [
        'from peft import AutoPeftModelForCausalLM',
        `model = AutoPeftModelForCausalLM.from_pretrained("${dir}")`,
      ].join('\n')
      return [command('peft', python, 'python')]
    }
    case 'bundle-zip':
      if (!zip) return []
      return [command('archive', `unzip ${quote(zip)} -d ${quote(name.replace(':', '-'))}`)]
    default:
      return []
  }
}
