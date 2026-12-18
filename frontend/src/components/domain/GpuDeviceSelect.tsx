import { useTranslation } from 'react-i18next'
import { Field, Select } from '@/components/ui'
import { gpuDeviceLabel, type GpuDeviceChoice } from '@/lib/gpuDevices'

/**
 * The job's card on a machine with more than one GPU (`services/gpu_devices`).
 *
 * On a single-card machine (Arch RTX 4060, DGX Spark GB10) it is not drawn at
 * all: there is nothing to choose and the job runs on that card. "Automatic"
 * (null) places the job on the card with the most free memory; if a specific
 * card is chosen, the job runs only on that card and waits if it is full.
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
