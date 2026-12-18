import { screen, waitFor } from '@testing-library/react'
import { beforeEach, describe, expect, it, vi } from 'vitest'
import { RunEvidenceTab } from './RunEvidenceTab'
import i18n from '@/i18n'
import { formatPercent, formatVram } from '@/lib/format'
import { mockApi, renderWithProviders } from '@/test/utils'

const RUN_ID = '11111111-1111-1111-1111-111111111111'

function evidence(overrides: Record<string, unknown> = {}) {
  return {
    run_id: RUN_ID,
    git: { commit: 'a'.repeat(40), dirty: false, branch: 'main' },
    library_versions: { torch: '2.14.0', peft: '0.14.0' },
    dataset: { split_hash: 'e'.repeat(64), content_hash: 'd'.repeat(64) },
    environment: {
      image: {
        ref: 'akort/training-text-classification:1',
        resolved: true,
        image_id: 'sha256:' + 'b'.repeat(64),
        repo_digest: null,
      },
      accelerator: {
        declared: null,
        measured: 'Apple Metal',
        kind: 'mps',
        cuda: null,
        cudnn: null,
        agreement: 'measured_only',
        effective: 'Apple Metal',
      },
      model_ref: 'distilbert-base-uncased',
      reproducibility: { verdict: 'reproducible', blockers: [], caveats: [] },
    },
    vram_calibration: {
      estimated_mb: 4000,
      measured_peak_mb: 4200,
      capacity_mb: 8192,
      method: 'analytic',
      predicted_zone: 'green',
      conditions: { quantization: '4bit-nf4', seq_len: 1024, batch_size: 2 },
      measured: true,
      error_ratio: 0.05,
      error_mb: 200,
      within_tolerance: true,
      direction: 'under',
      measured_zone: 'green',
      zone_shifted: false,
      note: 'Tahmin olculen tepe degerle uyumlu.',
    },
    ...overrides,
  }
}

function renderTab(payload: Record<string, unknown>) {
  vi.stubGlobal('fetch', mockApi({ [`/v1/runs/${RUN_ID}/evidence`]: payload }))
  return renderWithProviders(<RunEvidenceTab runId={RUN_ID} />)
}

describe('RunEvidenceTab', () => {
  beforeEach(() => {
    vi.unstubAllGlobals()
  })

  it('stamps a clean run as reproducible', async () => {
    renderTab(evidence())
    expect(await screen.findByText(i18n.t('evidence.verdict.reproducible'))).toBeInTheDocument()
  })

  it('lowers the verdict on a dirty working tree and writes the REASON', async () => {
    // Measured live: `git.dirty: true` was recorded and nothing anywhere
    // mentioned it.
    const payload = evidence({
      git: { commit: 'a'.repeat(40), dirty: true, branch: 'main' },
      environment: {
        ...(evidence().environment as Record<string, unknown>),
        reproducibility: {
          verdict: 'not_reproducible',
          blockers: ['The working tree was dirty (there were uncommitted changes).'],
          caveats: [],
        },
      },
    })
    renderTab(payload)
    expect(await screen.findByText(i18n.t('evidence.verdict.not_reproducible'))).toBeInTheDocument()
    expect(screen.getByText(/The working tree was dirty/)).toBeInTheDocument()
    expect(screen.getByText(i18n.t('evidence.dirty'))).toBeInTheDocument()
  })

  it('flags an image that only carries a tag', async () => {
    const env = evidence().environment as Record<string, unknown>
    renderTab(
      evidence({
        environment: {
          ...env,
          image: { ref: 'akort/x:1', resolved: false, reason: 'imaj bulunamadi' },
          reproducibility: {
            verdict: 'best_effort',
            blockers: [],
            caveats: ["The image's immutable ID could not be resolved."],
          },
        },
      }),
    )
    expect(await screen.findByText(i18n.t('evidence.verdict.best_effort'))).toBeInTheDocument()
    expect(screen.getByText(new RegExp(i18n.t('evidence.tagOnly')))).toBeInTheDocument()
  })

  it('shows the estimate and the measured peak together WITH THEIR CONDITIONS', async () => {
    // A different deviation at a different seq length is normal; without the
    // conditions, the size of the deviation alone says nothing.
    renderTab(evidence())
    await waitFor(() => expect(screen.getByText('4bit-nf4')).toBeInTheDocument())
    expect(screen.getByText('1024')).toBeInTheDocument()
    expect(screen.getByText(i18n.t('evidence.estimated'))).toBeInTheDocument()
    expect(screen.getByText(i18n.t('evidence.measuredPeak'))).toBeInTheDocument()
  })

  it('does NOT INVENT a zero deviation when the peak could not be measured', async () => {
    renderTab(
      evidence({
        vram_calibration: {
          estimated_mb: 4000,
          measured_peak_mb: null,
          capacity_mb: 8192,
          method: 'analytic',
          predicted_zone: 'green',
          conditions: {},
          measured: false,
          reason: 'Tepe VRAM olculemedi; bu host GPU bellegini raporlamiyor olabilir.',
        },
      }),
    )
    // The server's sentence is ASCII Turkish; the reason is built in the UI language
    // from structured fields (estimate present, no peak).
    expect(await screen.findByText(i18n.t('vramCalibration.peak_unmeasured'))).toBeInTheDocument()
    expect(screen.queryByText(/Tepe VRAM olculemedi/)).not.toBeInTheDocument()
    expect(screen.queryByText(i18n.t('evidence.deviation'))).not.toBeInTheDocument()
  })

  it('states a zone shift separately because the assurance given was wrong', async () => {
    renderTab(
      evidence({
        vram_calibration: {
          ...(evidence().vram_calibration as Record<string, unknown>),
          measured_peak_mb: 7500,
          error_mb: 3500,
          error_ratio: 0.875,
          within_tolerance: false,
          measured_zone: 'yellow',
          zone_shifted: true,
          note: 'Tahmin OLCULENDEN DUSUKTU.',
        },
      }),
    )
    expect(
      await screen.findByText(
        i18n.t('evidence.zoneShifted', { predicted: 'green', measured: 'yellow' }),
      ),
    ).toBeInTheDocument()
    // Estimate below the measurement (`direction: under`): the note is in the UI language.
    expect(screen.getByText(i18n.t('vramCalibration.under'))).toBeInTheDocument()
    expect(screen.queryByText('Tahmin OLCULENDEN DUSUKTU.')).not.toBeInTheDocument()
  })

  it("the host RAM estimate and the job's measured peak sit side by side", async () => {
    renderTab(
      evidence({
        vram_calibration: {
          ...(evidence().vram_calibration as Record<string, unknown>),
          host_ram: {
            estimated_mb: 3000,
            measured_peak_mb: 3300,
            calibrated_from: null,
            error_ratio: 0.1,
            error_mb: 300,
          },
        },
      }),
    )
    const row = await screen.findByTestId('host-ram-calibration')
    expect(screen.getByText(i18n.t('evidence.hostRam'))).toBeInTheDocument()
    expect(row.textContent).toBe(
      `${i18n.t('evidence.hostRamValues', {
        estimated: formatVram(3000),
        measured: formatVram(3300),
      })} · ${i18n.t('evidence.hostRamDeviation', { deviation: formatPercent(0.1) })}`,
    )
  })

  it('the row is hidden when there is neither a host RAM measurement nor an estimate', async () => {
    renderTab(evidence())
    await waitFor(() => expect(screen.getByText('4bit-nf4')).toBeInTheDocument())
    expect(screen.queryByTestId('host-ram-calibration')).not.toBeInTheDocument()
  })
})
