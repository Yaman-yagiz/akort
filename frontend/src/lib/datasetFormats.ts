/**
 * Dataset format detection (R20): types and reading the start of the file.
 *
 * Detection is done ON THE SERVER (`POST /v1/dataset-formats/detect`): the same
 * validation pipeline feeds both the preview and the post-upload validation,
 * so a row that looks valid in the preview is not rejected after upload.
 */

export interface DatasetFormatInfo {
  format: string
  modality: string | null
  task_type: string | null
  required_keys: string[]
  example: string
  templates: Array<{ key: string; name: string }>
  sample_available: boolean
}

export interface FormatCandidate {
  format: string
  matched_rows: number
  match_ratio: number
  specificity: number
  valid_rows: number
  checked_rows: number
  errors: Array<{ line: number; code: string; message: string }>
  templates: Array<{ key: string; name: string }>
}

export interface FormatDetection {
  detected: string | null
  candidates: FormatCandidate[]
  sampled_rows: number
  parse_errors: Array<{ line: number; code: string; message: string }>
  columns: string[]
  preview: Array<Record<string, unknown>>
}

/** The leading part read for detection. A large file is not read in full in the browser. */
export const SNIFF_BYTES = 256 * 1024

function blobText(blob: Blob): Promise<string> {
  if (typeof blob.text === 'function') return blob.text()
  return new Promise((resolve, reject) => {
    const reader = new FileReader()
    reader.onload = () => resolve(String(reader.result ?? ''))
    reader.onerror = () => reject(reader.error)
    reader.readAsText(blob)
  })
}

/**
 * Reads the first `bytes` bytes of the file as text. If the file is larger, the
 * last (partial) line is dropped; otherwise the server would report it as
 * "gecersiz JSON".
 */
export async function readHead(file: Blob, bytes = SNIFF_BYTES): Promise<string> {
  const text = await blobText(file.slice(0, bytes))
  if (file.size <= bytes) return text
  const cut = text.lastIndexOf('\n')
  return cut > 0 ? text.slice(0, cut) : text
}

/** Do the three ratios sum to 1 (with floating-point tolerance). */
export function splitRatiosValid(train: number, validation: number, test: number): boolean {
  const values = [train, validation, test]
  if (values.some((value) => !Number.isFinite(value) || value < 0 || value > 1)) return false
  return Math.abs(train + validation + test - 1) < 1e-6
}
