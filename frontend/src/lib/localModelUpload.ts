import { ApiError, api } from '@/lib/api'
import type { LocalUploadStatus } from '@/lib/types'

/**
 * Model upload from the browser (GitHub #4): a GGUF file or a Hugging Face folder.
 *
 * The server receives files in chunks (`PUT .../files/{i}?offset=`); if the network
 * drops, the byte where it stopped is read from the upload status and it resumes there.
 * The chunk size comes from the server (`chunk_bytes`).
 */

/** Extensions the server accepts (backend services/local_model_uploads.ALLOWED_SUFFIXES). */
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
  /** Relative path inside the folder (e.g. `tokenizer.json`). */
  path: string
  file: File
}

export interface UploadSelection {
  items: UploadItem[]
  /** Files that will not be uploaded (pickle weights, .py, hidden files, images). */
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
 * Prepares the selected files for upload. With a folder selection (`webkitdirectory`)
 * the top folder name is dropped; hidden files and disallowed extensions are
 * skipped and listed (the server would reject them anyway).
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
  // A GGUF is uploaded alone: the README/JSON next to it is skipped.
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
    if (signal?.aborted) throw new DOMException('Upload cancelled', 'AbortError')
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
      // If the server reports another position (a half-finished chunk), it resumes from there.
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

/** Starts the upload or (`resumeId`) resumes it; returns the path to inspect when done. */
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
    if (!item) throw new Error(`File not in the selection: ${file.path}`)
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
