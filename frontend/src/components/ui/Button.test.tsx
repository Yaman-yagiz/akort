import { render, screen } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import type { FormEvent } from 'react'
import { describe, expect, it, vi } from 'vitest'
import { Button } from './primitives'

describe('Button', () => {
  it('a plain button inside a form does not submit it; a submitting button says submit explicitly', async () => {
    // In HTML a button's default type is `submit`: the MFA key copy button
    // submitted the code form with an empty code.
    const onSubmit = vi.fn((event: FormEvent) => event.preventDefault())
    const onCopy = vi.fn()
    render(
      <form onSubmit={onSubmit}>
        <Button onClick={onCopy}>Kopyala</Button>
        <Button type="submit">Gonder</Button>
      </form>,
    )
    await userEvent.click(screen.getByRole('button', { name: 'Kopyala' }))
    expect(onCopy).toHaveBeenCalledTimes(1)
    expect(onSubmit).not.toHaveBeenCalled()
    expect(screen.getByRole('button', { name: 'Kopyala' })).toHaveAttribute('type', 'button')

    await userEvent.click(screen.getByRole('button', { name: 'Gonder' }))
    expect(onSubmit).toHaveBeenCalledTimes(1)
  })
})
