import { render, screen } from '@testing-library/react'
import { afterEach, describe, expect, it } from 'vitest'
import i18n from '@/i18n'
import { DistributionBar } from './SimpleCharts'

describe('Distribution bar legend', () => {
  afterEach(async () => {
    await i18n.changeLanguage('tr')
  })

  it('writes the share in the interface language: "81.5%" in English, "%81,5" in Turkish', async () => {
    await i18n.changeLanguage('en')
    const { unmount } = render(<DistributionBar distribution={{ train: 163, test: 37 }} />)
    expect(screen.getByText(/163 · 81\.5%/)).toBeInTheDocument()
    unmount()

    await i18n.changeLanguage('tr')
    render(<DistributionBar distribution={{ train: 163, test: 37 }} />)
    expect(screen.getByText(/163 · %81,5/)).toBeInTheDocument()
  })
})
