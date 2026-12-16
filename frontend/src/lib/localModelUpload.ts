import { ApiError, api } from '@/lib/api'
import type { LocalUploadStatus } from '@/lib/types'

/**
 * Tarayicidan model yukleme (GitHub #4): GGUF dosyasi ya da Hugging Face klasoru.
 *
 * Sunucu dosyalari parca parca alir (`PUT .../files/{i}?offset=`); ag koparsa
 * yukleme durumundan kalinan bayt okunup oradan surulur. Parca boyutu sunucudan
 * gelir (`chunk_bytes`).
 */

/** Sunucunun kabul ettigi uzantilar (backend services/local_model_uploads.ALLOWED_SUFFIXES). */
export const ALLOWED_SUFFIXES = [
  '.gguf',
  '.json',
  '.jinja',
  '.md',
  '.model',
  '.safetensors',
  '.tiktoken',
  '.txt',
  '.vocab',
] as const

export interface UploadItem {
  /** Klasor ici goreli yol (or. `tokenizer.json`). */
  path: string
  file: File
}

export interface UploadSelection {
  items: UploadItem[]
  /** Yuklenmeyecek dosyalar (pickle agirlik, .py, gizli dosya, resim). */
  skipped: string[]
  format: 'gguf' | 'hf' | null
  totalBytes: number
}

export interface UploadProgress {
  sentBytes: number
  totalBytes: number
}

function suffix(name: string): string {
  const dot = name.lastIndexOf('.')
  return dot >= 0 ? name.slice(dot).toLowerCase() : ''
}

/**
 * Secilen dosyalari yuklemeye hazirlar. Klasor seciminde (`webkitdirectory`)
 * en ustteki klasor adi atilir; gizli dosyalar ve izin verilmeyen uzantilar
 * atlanir ve listelenir (sunucu onlari zaten reddederdi).
 */
export function prepareSelection(files: File[]): UploadSelection {
  const items: UploadItem[] = []
  const skipped: string[] = []
  for (const file of files) {
    const relative = (file.webkitRelativePath || file.name).split('/')
    const parts = relative.length > 1 ? relative.slice(1) : relative
    const path = parts.join('/')
    const hidden = parts.some((part) => part.startsWith('.'))
    if (
      hidden ||
      !(ALLOWED_SUFFIXES as readonly string[]).includes(suffix(path)) ||
      parts.length > 3
    ) {
      skipped.push(path)
      continue
    }
    items.push({ path, file })
  }
  const ggufs = items.filter((item) => suffix(item.path) === '.gguf')
  const format =
    ggufs.length > 0 ? 'gguf' : items.some((item) => item.path === 'config.json') ? 'hf' : null
  // GGUF tek basina yuklenir: yanindaki README/JSON atlanir.
  const chosen = format === 'gguf' ? ggufs : items
  if (format === 'gguf') {
    for (const item of items) if (suffix(item.path) !== '.gguf') skipped.push(item.path)
  }
  return {
    items: chosen,
    skipped,
    format,
    totalBytes: chosen.reduce((sum, item) => sum + item.file.size, 0),
  }
}

const RETRIES = 3

async function sendFile(
  status: LocalUploadStatus,
  index: number,
  item: UploadItem,
  progress: (delta: number) => void,
  signal?: AbortSignal,
): Promise<void> {
  const size = status.files[index]!.size_bytes
  let offset = status.files[index]!.received_bytes
  let failures = 0
  while (offset < size) {
    if (signal?.aborted) throw new DOMException('Yukleme iptal edildi', 'AbortError')
    const chunk = item.file.slice(offset, Math.min(offset + status.chunk_bytes, size))
    try {
      const result = await api.putBytes<{ index: number; received_bytes: number }>(
        `/v1/base-models/local/uploads/${status.id}/files/${index}`,
        chunk,
        { offset },
        signal,
      )
      progress(result.received_bytes - offset)
      offset = result.received_bytes
      failures = 0
    } catch (error) {
      if (signal?.aborted) throw error
      // Sunucu baska bir konum bildiriyorsa (yarida kalan parca) oradan surulur.
      const received =
        error instanceof ApiError && error.code === 'local_upload_offset_mismatch'
          ? Number(error.detail.received_bytes)
          : NaN
      failures += 1
      if (failures > RETRIES) throw error
      if (Number.isFinite(received)) {
        progress(received - offset)
        offset = received
      }
    }
  }
}

/** Yuklemeyi baslatir ya da (`resumeId`) surer; bitince incelenecek yolu dondurur. */
export async function uploadLocalModel(
  name: string,
  selection: UploadSelection,
  options: {
    onProgress?: (progress: UploadProgress) => void
    onStarted?: (uploadId: string) => void
    signal?: AbortSignal
    resumeId?: string
  } = {},
): Promise<{ path: string; format: string }> {
  const status = options.resumeId
    ? await api.get<LocalUploadStatus>(`/v1/base-models/local/uploads/${options.resumeId}`)
    : await api.post<LocalUploadStatus>('/v1/base-models/local/uploads', {
        name,
        files: selection.items.map((item) => ({ path: item.path, size_bytes: item.file.size })),
      })
  options.onStarted?.(status.id)
  const totalBytes = status.files.reduce((sum, file) => sum + file.size_bytes, 0)
  let sentBytes = status.files.reduce((sum, file) => sum + file.received_bytes, 0)
  options.onProgress?.({ sentBytes, totalBytes })
  for (const [index, file] of status.files.entries()) {
    const item = selection.items.find((candidate) => candidate.path === file.path)
    if (!item) throw new Error(`Dosya secimde yok: ${file.path}`)
    await sendFile(
      status,
      index,
      item,
      (delta) => {
        sentBytes += delta
        options.onProgress?.({ sentBytes, totalBytes })
      },
      options.signal,
    )
  }
  return api.post<{ path: string; format: string }>(
    `/v1/base-models/local/uploads/${status.id}/complete`,
  )
}

export function abortLocalUpload(uploadId: string): Promise<void> {
  return api.delete<void>(`/v1/base-models/local/uploads/${uploadId}`)
}
