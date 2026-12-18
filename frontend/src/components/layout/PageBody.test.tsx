import { render } from '@testing-library/react'
import { describe, expect, it } from 'vitest'
import { PageBody } from './AppShell'

describe('PageBody', () => {
  it('keeps absolutely positioned children in its own scroll area', () => {
    // Without a positioned ancestor, `sr-only` texts (primary metric cell)
    // overflowed the scroll area and lengthened the document: after the content
    // ended, the outer page kept scrolling.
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
