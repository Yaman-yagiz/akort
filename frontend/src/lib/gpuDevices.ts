import type { TFunction } from 'i18next'
import { formatVram } from '@/lib/format'

/** Secicinin gosterdigi kart; egitim (envanter) ve oturum (doluluk) ayni seklini kullanir. */
export interface GpuDeviceChoice {
  index: number
  name: string
  memory_total_mb: number | null
  /** Son nabzin olctugu kullanim; bilinmiyorsa gosterilmez. */
  memory_used_mb?: number | null
}

export function gpuDeviceLabel(device: GpuDeviceChoice, t: TFunction): string {
  const parts = [t('gpuDevices.card', { index: device.index }), device.name]
  if (device.memory_total_mb != null) parts.push(formatVram(device.memory_total_mb))
  if (device.memory_used_mb != null) {
    parts.push(t('gpuDevices.inUse', { used: formatVram(device.memory_used_mb) }))
  }
  return parts.join(' · ')
}
