/**
 * Veri seti formati tespiti (R20): tipler ve dosyanin basini okuma.
 *
 * Tespit SUNUCUDA yapilir (`POST /v1/dataset-formats/detect`): ayni
 * dogrulama hatti hem onizlemeyi hem yukleme sonrasi dogrulamayi besler,
 * boylece onizlemede gecerli gorunen satir yuklemeden sonra reddedilmez.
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

/** Tespit icin okunan bas kisim. Buyuk dosyanin tamami tarayicida okunmaz. */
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
 * Dosyanin ilk `bytes` baytini metin olarak okur. Dosya daha buyukse son
 * (yarim kalmis) satir atilir; aksi halde sunucu onu "gecersiz JSON" diye
 * raporlardi.
 */
export async function readHead(file: Blob, bytes = SNIFF_BYTES): Promise<string> {
  const text = await blobText(file.slice(0, bytes))
  if (file.size <= bytes) return text
  const cut = text.lastIndexOf('\n')
  return cut > 0 ? text.slice(0, cut) : text
}

/** Uc oranin toplami 1 mi (kayan nokta toleransiyla). */
export function splitRatiosValid(train: number, validation: number, test: number): boolean {
  const values = [train, validation, test]
  if (values.some((value) => !Number.isFinite(value) || value < 0 || value > 1)) return false
  return Math.abs(train + validation + test - 1) < 1e-6
}
