import { screen, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { GetCodeDialog } from './GetCodeDialog'
import { useToastStore } from '@/components/ui/feedback'
import i18n from '@/i18n'
import { renderWithProviders } from '@/test/utils'

const t = (key: string, options?: Record<string, unknown>) => i18n.t(key, options)

const BODY = { name: 'log-siniflandirici', template_key: 'text-classification' }

function mount(previewPending = false) {
  renderWithProviders(
    <GetCodeDialog open onClose={() => {}} body={BODY} previewPending={previewPending} />,
  )
  return screen.getByRole('dialog', { name: t('trainingForm.code.title') })
}

describe('Get code dialog', () => {
  beforeEach(() => useToastStore.setState({ toasts: [] }))
  afterEach(() => {
    Object.defineProperty(navigator, 'clipboard', { value: undefined, configurable: true })
  })

  it('switches between curl and Python; after copying the button says "copied"', async () => {
    const writeText = vi.fn<(text: string) => Promise<void>>(async () => undefined)
    Object.defineProperty(navigator, 'clipboard', { value: { writeText }, configurable: true })
    const dialog = mount(true)
    const snippet = within(dialog).getByTestId('get-code-snippet')
    expect(snippet).toHaveTextContent('curl -sS -X POST')
    // If preview approval is pending, the snippet has a comment that says so.
    expect(snippet).toHaveTextContent(t('trainingForm.code.previewHint'))
    expect(snippet).not.toHaveTextContent('import httpx')

    await userEvent.click(within(dialog).getByRole('radio', { name: 'Python (httpx)' }))
    expect(snippet).toHaveTextContent('import httpx')
    expect(snippet).not.toHaveTextContent('curl -sS')

    await userEvent.click(within(dialog).getByRole('button', { name: t('app.copy') }))
    expect(writeText).toHaveBeenCalledWith(expect.stringContaining('import httpx'))
    expect(writeText.mock.calls[0]![0]).toContain('"log-siniflandirici"')
    expect(
      await within(dialog).findByRole('button', { name: t('trainingForm.code.copied') }),
    ).toBeInTheDocument()
    expect(useToastStore.getState().toasts).toHaveLength(0)
    // After a short time the button returns to its normal state; a second copy is possible.
    expect(
      await within(dialog).findByRole('button', { name: t('app.copy') }, { timeout: 3000 }),
    ).toBeInTheDocument()
  })

  it('if copying fails it does not say "copied" and shows a warning', async () => {
    Object.defineProperty(navigator, 'clipboard', { value: undefined, configurable: true })
    Object.defineProperty(document, 'execCommand', { value: () => false, configurable: true })
    const dialog = mount()
    await userEvent.click(within(dialog).getByRole('button', { name: t('app.copy') }))
    expect(useToastStore.getState().toasts.at(-1)).toMatchObject({
      tone: 'warn',
      title: t('app.copyFailed'),
    })
    expect(within(dialog).queryByRole('button', { name: t('trainingForm.code.copied') })).toBeNull()
  })
})
