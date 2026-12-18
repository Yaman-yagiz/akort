import { screen } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { beforeEach, describe, expect, it, vi } from 'vitest'
import { MarkdownCardPanel } from './MarkdownCardPanel'
import { useToastStore } from '@/components/ui/feedback'
import i18n from '@/i18n'
import { ApiError } from '@/lib/api'
import { renderWithProviders } from '@/test/utils'

const t = (key: string, options?: Record<string, unknown>) => i18n.t(key, options)

function mount(onSave: (markdown: string) => Promise<void>, edited: string | null = null) {
  renderWithProviders(
    <MarkdownCardPanel
      title="Model karti"
      generated="# Otomatik kart"
      edited={edited}
      canEdit
      onSave={onSave}
    />,
  )
}

describe('Editable Markdown card', () => {
  beforeEach(() => useToastStore.setState({ toasts: [] }))

  it('cancelling an edit saves nothing; the automatic text shows again', async () => {
    const onSave = vi.fn(async () => undefined)
    mount(onSave)
    await userEvent.click(screen.getByRole('button', { name: t('datasets.cardEdit') }))
    const editor = screen.getByRole('textbox', { name: t('datasets.cardEdit') })
    expect(editor).toHaveValue('# Otomatik kart')
    // Without an edited card, "back to the automatic card" is not offered.
    expect(screen.queryByRole('button', { name: t('dataOps.cardReset') })).toBeNull()
    await userEvent.type(editor, ' ek')
    await userEvent.click(screen.getByRole('button', { name: t('app.cancel') }))
    expect(onSave).not.toHaveBeenCalled()
    expect(screen.queryByRole('textbox')).toBeNull()
    expect(screen.getByText('# Otomatik kart')).toBeInTheDocument()
  })

  it('an edited card is reverted to the automatic card: empty text is saved', async () => {
    const onSave = vi.fn(async () => undefined)
    mount(onSave, '# Elle yazilan kart')
    expect(screen.getByText(t('datasets.cardEdited'))).toBeInTheDocument()
    await userEvent.click(screen.getByRole('button', { name: t('datasets.cardEdit') }))
    expect(screen.getByRole('textbox')).toHaveValue('# Elle yazilan kart')
    await userEvent.click(screen.getByRole('button', { name: t('dataOps.cardReset') }))
    expect(onSave).toHaveBeenCalledWith('')
    expect(useToastStore.getState().toasts.at(-1)).toMatchObject({
      tone: 'ok',
      title: t('dataOps.cardSaved'),
    })
    expect(screen.queryByRole('textbox')).toBeNull()
  })

  it("if saving is rejected the server's message is stated and the editor stays open", async () => {
    const onSave = vi.fn(async () => {
      throw new ApiError(409, {
        code: 'card_locked',
        message: 'Kart baska biri tarafindan kilitli.',
        detail: {},
      })
    })
    mount(onSave)
    await userEvent.click(screen.getByRole('button', { name: t('datasets.cardEdit') }))
    await userEvent.clear(screen.getByRole('textbox'))
    await userEvent.type(screen.getByRole('textbox'), '# Yeni kart')
    await userEvent.click(screen.getByRole('button', { name: t('dataOps.cardSave') }))
    expect(onSave).toHaveBeenCalledWith('# Yeni kart')
    expect(useToastStore.getState().toasts.at(-1)).toMatchObject({
      tone: 'danger',
      title: 'Kart baska biri tarafindan kilitli.',
    })
    expect(screen.getByRole('textbox')).toHaveValue('# Yeni kart')
    expect(screen.getByRole('button', { name: t('dataOps.cardSave') })).toBeEnabled()
  })
})
