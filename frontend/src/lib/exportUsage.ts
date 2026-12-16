/**
 * Disa aktarilan ciktinin "sonra ne yapacagim" komutlari (HF Hub "Use this
 * model -> Local Apps" kalibi).
 *
 * Komutlar GERCEK dosya adlarindan uretilir (disa aktarimin artifact
 * listesi); dosya yoksa komut da yoktur. Sir/token degeri yazilmaz.
 */

export type UsageTool = 'ollama' | 'llamacpp' | 'transformers' | 'peft' | 'vllm' | 'archive'

export interface UsageCommand {
  tool: UsageTool
  /** Komutun kisa aciklamasi: arac adi (urun adi, cevrilmez). */
  label: string
  command: string
  language: 'shell' | 'python'
}

export interface UsageInput {
  target: string
  /** Artifact adlari (dosya ya da klasor adi). */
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

/** Ollama model adi: kucuk harf, [a-z0-9._-], surum etiketi `:vN`. */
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
  const gguf = input.files.find((file) => file.toLowerCase().endsWith('.gguf'))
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
      // Taban model adapter_config.json icinden okunur; elle yazilmaz.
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
