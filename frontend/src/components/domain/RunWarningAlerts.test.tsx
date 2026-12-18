import { screen } from '@testing-library/react'
import { describe, expect, it } from 'vitest'
import i18n from '@/i18n'
import type { JobEventEntry } from '@/lib/types'
import { findRawKeys } from '@/test/rawKeys'
import { renderWithProviders } from '@/test/utils'
import { RunWarningAlerts } from './RunWarningAlerts'

const t = (key: string) => i18n.t(key)

function warning(payload: Record<string, unknown>, ts = '2026-10-21T12:00:00Z'): JobEventEntry {
  return { id: crypto.randomUUID(), ts, type: 'warning', payload_json: payload }
}

const ETA = warning({
  code: 'eta_exceeds_time_limit',
  projected_seconds: 34 * 3600,
  limit_seconds: 24 * 3600,
  eta_seconds: 33 * 3600,
  stop_step: 14312,
  total_steps: 19768,
  auto_resume_max: 3,
  variant: 'auto',
})

describe('Run warnings', () => {
  it('at time-limit risk states the step it will stop at and the automatic resume', () => {
    const { container } = renderWithProviders(<RunWarningAlerts events={[ETA]} />)

    expect(screen.getByText(t('runWarnings.titles.eta_exceeds_time_limit'))).toBeInTheDocument()
    const body = container.textContent ?? ''
    expect(body).toMatch(/14[.,]312/)
    expect(body).toMatch(/en fazla 3 kez|at most 3 times/)
    expect(findRawKeys(container)).toEqual([])
  })

  it('links to the resume job when auto-resume is on', () => {
    renderWithProviders(
      <RunWarningAlerts
        events={[
          warning({
            code: 'auto_resumed',
            resumed: true,
            resume_job_id: 'job-2',
            resume_step: 14312,
            attempt: 1,
            max_attempts: 3,
          }),
        ]}
      />,
    )

    expect(screen.getByText(t('runWarnings.titles.auto_resumed'))).toBeInTheDocument()
    expect(screen.getByRole('link', { name: t('runWarnings.openResumeJob') })).toHaveAttribute(
      'href',
      '/app/runs/job-2',
    )
  })

  it('states the reason when it did not resume', () => {
    const { container } = renderWithProviders(
      <RunWarningAlerts
        events={[
          warning({
            code: 'auto_resume_skipped',
            reason: 'no_progress',
            variant: 'no_progress',
            resumed_from_step: 500,
          }),
        ]}
      />,
    )

    expect(screen.getByText(t('runWarnings.titles.auto_resume_skipped'))).toBeInTheDocument()
    expect(container.textContent).toContain('500')
    expect(findRawKeys(container)).toEqual([])
  })

  it('shows only the newest of each code and none without a translation', () => {
    const { container } = renderWithProviders(
      <RunWarningAlerts
        events={[
          ETA,
          { ...ETA, id: 'eski', payload_json: { ...ETA.payload_json, stop_step: 999 } },
          warning({ code: 'bilinmeyen_kod' }),
        ]}
      />,
    )

    expect(screen.getAllByText(t('runWarnings.titles.eta_exceeds_time_limit'))).toHaveLength(1)
    expect(container.textContent).not.toContain('999')
    expect(container.textContent).not.toContain('bilinmeyen_kod')
  })

  it('draws nothing without warnings', () => {
    const { container } = renderWithProviders(<RunWarningAlerts events={[]} />)
    expect(container).toBeEmptyDOMElement()
  })
})
