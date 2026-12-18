import type { TFunction } from 'i18next'
import { formatVram } from '@/lib/format'

/** The card shown by the picker; training (inventory) and session (usage) use the same shape. */
export interface GpuDeviceChoice {
  index: number
  name: string
  memory_total_mb: number | null
  /** Usage measured by the last pulse; not shown if unknown. */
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
