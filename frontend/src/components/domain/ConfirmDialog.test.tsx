import { screen, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { useState } from 'react'
import { describe, expect, it, vi } from 'vitest'
import { ConfirmActionDialog, ConfirmDeleteDialog } from './ConfirmDialog'
import i18n from '@/i18n'
import { renderWithProviders } from '@/test/utils'

const t = (key: string, options?: Record<string, unknown>) => i18n.t(key, options)

/** Wrapper that can be closed and reopened: to see that the fields are cleared. */
function DeleteHarness({ onConfirm }: { onConfirm: (name: string, reason: string) => void }) {
  const [open, setOpen] = useState(true)
  return (
    <>
      <button type="button" onClick={() => setOpen(true)}>
        yeniden ac
      </button>
      <ConfirmDeleteDialog
        open={open}
        onClose={() => setOpen(false)}
        onConfirm={onConfirm}
        title="Kosuyu iptal et"
        description="Bu islem geri alinamaz."
        expectedName="log-siniflandirici"
        requireReason
      />
    </>
  )
}

describe('Confirm dialog that requires typing the name', () => {
  it('cannot be confirmed before the name and reason are typed; both are passed to the confirmation', async () => {
    const onConfirm = vi.fn()
    renderWithProviders(<DeleteHarness onConfirm={onConfirm} />)
    const dialog = screen.getByRole('dialog', { name: 'Kosuyu iptal et' })
    const confirm = within(dialog).getByRole('button', { name: t('app.confirm') })
    expect(confirm).toBeDisabled()

    const [nameInput, reasonInput] = [
      within(dialog).getByRole('textbox', { name: new RegExp(t('app.typeToConfirm')) }),
      within(dialog).getByRole('textbox', { name: new RegExp(t('training.cancelReason')) }),
    ]
    await userEvent.type(nameInput, 'log-sinif')
    // Wrong name: the warning shows, the button stays disabled.
    expect(within(dialog).getByText(t('validation.nameMismatch'))).toBeInTheDocument()
    expect(confirm).toBeDisabled()

    await userEvent.type(nameInput, 'landirici')
    expect(within(dialog).queryByText(t('validation.nameMismatch'))).toBeNull()
    // The name is right but the reason is empty (whitespace alone does not count either).
    await userEvent.type(reasonInput, '   ')
    expect(confirm).toBeDisabled()
    await userEvent.type(reasonInput, 'yanlis veri seti')
    expect(confirm).toBeEnabled()

    await userEvent.click(confirm)
    expect(onConfirm).toHaveBeenCalledWith('log-siniflandirici', '   yanlis veri seti')
  })

  it('after cancelling and reopening the fields are empty', async () => {
    renderWithProviders(<DeleteHarness onConfirm={() => {}} />)
    const dialog = screen.getByRole('dialog')
    await userEvent.type(
      within(dialog).getByRole('textbox', { name: new RegExp(t('app.typeToConfirm')) }),
      'log',
    )
    await userEvent.click(within(dialog).getByRole('button', { name: t('app.cancel') }))
    expect(screen.queryByRole('dialog')).toBeNull()

    await userEvent.click(screen.getByRole('button', { name: 'yeniden ac' }))
    const reopened = screen.getByRole('dialog')
    expect(
      within(reopened).getByRole('textbox', { name: new RegExp(t('app.typeToConfirm')) }),
    ).toHaveValue('')
    expect(
      within(reopened).getByRole('textbox', { name: new RegExp(t('training.cancelReason')) }),
    ).toHaveValue('')
  })
})

describe('Confirm dialog without typing the name', () => {
  it('explains the outcome; a custom confirm label and cancel go to separate callbacks', async () => {
    const onConfirm = vi.fn()
    const onClose = vi.fn()
    renderWithProviders(
      <ConfirmActionDialog
        open
        onClose={onClose}
        onConfirm={onConfirm}
        title="Herkese acik yayinla"
        description="Model herkese acik olur."
        consequence="Yayindan sonra geri cekmek Hub uzerinden yapilir."
        confirmLabel="Yayinla"
      />,
    )
    const dialog = screen.getByRole('dialog', { name: 'Herkese acik yayinla' })
    expect(within(dialog).getByRole('alert')).toHaveTextContent('Model herkese acik olur.')
    expect(
      within(dialog).getByText('Yayindan sonra geri cekmek Hub uzerinden yapilir.'),
    ).toBeInTheDocument()
    expect(within(dialog).queryByRole('button', { name: t('app.confirm') })).toBeNull()

    await userEvent.click(within(dialog).getByRole('button', { name: t('app.cancel') }))
    expect(onClose).toHaveBeenCalledTimes(1)
    expect(onConfirm).not.toHaveBeenCalled()

    await userEvent.click(within(dialog).getByRole('button', { name: 'Yayinla' }))
    expect(onConfirm).toHaveBeenCalledTimes(1)
  })
})
