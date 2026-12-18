import { render, screen } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { useState } from 'react'
import { describe, expect, it } from 'vitest'
import { Dialog } from './feedback'

function Harness({ nested = false }: { nested?: boolean }) {
  const [open, setOpen] = useState(false)
  const [inner, setInner] = useState(false)
  return (
    <>
      <button onClick={() => setOpen(true)}>ac</button>
      <Dialog
        open={open}
        onClose={() => setOpen(false)}
        title="Baslik"
        footer={<button onClick={() => setOpen(false)}>vazgec</button>}
      >
        <input aria-label="ad" />
        {nested && <button onClick={() => setInner(true)}>ic</button>}
        <Dialog open={inner} onClose={() => setInner(false)} title="Ic">
          <input aria-label="onay" />
        </Dialog>
      </Dialog>
    </>
  )
}

describe('Dialog accessibility', () => {
  it('on open the focus goes to the first field, on close it returns to the opening button', async () => {
    const user = userEvent.setup()
    render(<Harness />)
    const opener = screen.getByRole('button', { name: 'ac' })
    await user.click(opener)
    expect(screen.getByRole('dialog', { name: 'Baslik' })).toBeInTheDocument()
    expect(screen.getByLabelText('ad')).toHaveFocus()
    await user.keyboard('{Escape}')
    expect(screen.queryByRole('dialog')).not.toBeInTheDocument()
    expect(opener).toHaveFocus()
  })

  it('Tab does not leave the dialog', async () => {
    const user = userEvent.setup()
    render(<Harness />)
    await user.click(screen.getByRole('button', { name: 'ac' }))
    const dialog = screen.getByRole('dialog')
    for (let i = 0; i < 6; i += 1) {
      await user.tab()
      expect(dialog.contains(document.activeElement)).toBe(true)
    }
    await user.tab({ shift: true })
    expect(dialog.contains(document.activeElement)).toBe(true)
  })

  it('in nested dialogs Escape closes only the top dialog', async () => {
    const user = userEvent.setup()
    render(<Harness nested />)
    await user.click(screen.getByRole('button', { name: 'ac' }))
    await user.click(screen.getByRole('button', { name: 'ic' }))
    expect(screen.getByLabelText('onay')).toHaveFocus()
    await user.keyboard('{Escape}')
    expect(screen.queryByRole('dialog', { name: 'Ic' })).not.toBeInTheDocument()
    expect(screen.getByRole('dialog', { name: 'Baslik' })).toBeInTheDocument()
    expect(screen.getByRole('button', { name: 'ic' })).toHaveFocus()
  })
})
