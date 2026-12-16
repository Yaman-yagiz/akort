import { useTranslation } from 'react-i18next'
import { Field, Select } from '@/components/ui'
import { gpuDeviceLabel, type GpuDeviceChoice } from '@/lib/gpuDevices'

/**
 * Birden fazla GPU'lu makinede isin karti (`services/gpu_devices`).
 *
 * Tek kartli makinede (Arch RTX 4060, DGX Spark GB10) hic cizilmez: secilecek
 * bir sey yoktur ve is o kartta kosar. "Otomatik" (null) isi en cok bos yeri
 * olan karta yerlestirir; belirli bir kart secilirse is yalnizca o kartta
 * kosar, o kart doluysa bekler.
 */
export function GpuDeviceSelect({
  devices,
  value,
  onChange,
  hint,
  className,
}: {
  devices: readonly GpuDeviceChoice[]
  value: number | null
  onChange: (value: number | null) => void
  hint?: string
  className?: string
}) {
  const { t } = useTranslation()
  if (devices.length < 2) return null
  return (
    <div data-testid="gpu-device-select" className={className}>
      <Field label={t('gpuDevices.label')} hint={hint ?? t('gpuDevices.hint')}>
        <Select
          value={value === null ? '' : String(value)}
          onChange={(event) =>
            onChange(event.target.value === '' ? null : Number(event.target.value))
          }
        >
          <option value="">{t('gpuDevices.auto')}</option>
          {devices.map((device) => (
            <option key={device.index} value={String(device.index)}>
              {gpuDeviceLabel(device, t)}
            </option>
          ))}
        </Select>
      </Field>
    </div>
  )
}
