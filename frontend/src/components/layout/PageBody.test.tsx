import { render } from '@testing-library/react'
import { describe, expect, it } from 'vitest'
import { PageBody } from './AppShell'

describe('PageBody', () => {
  it('mutlak konumlu alt ogeleri kendi kaydirma alaninda tutar', () => {
    // Konumlanmis ata olmadan `sr-only` metinler (birincil metrik hucresi)
    // kaydirma alaninin disina tasiyor, belgeyi uzatiyordu: icerik bittikten
    // sonra dis sayfa kaymaya devam ediyordu.
    const { container } = render(
      <PageBody>
        <span className="sr-only">yüksek daha iyi</span>
      </PageBody>,
    )
    const body = container.firstElementChild as HTMLElement
    expect(body.className).toMatch(/\brelative\b/)
    expect(body.className).toMatch(/\boverflow-y-auto\b/)
  })
})
