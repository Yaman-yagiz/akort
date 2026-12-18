import { screen, waitFor } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { beforeEach, expect, it, vi } from 'vitest'
import { CommandPalette, GlobalSearchTrigger } from './CommandPalette'
import { openCommandPalette } from '@/lib/commandPalette'
import { renderWithProviders } from '@/test/utils'

/**
 * Navigating 14 menus and 24 routes with the mouse is slow. These tests pin
 * that the palette works with the keyboard and that users can find their OWN
 * records.
 */

const DATASETS = {
  items: [{ id: 'd1', name: 'Siber Guvenlik Loglari', dataset_format: 'text-classification' }],
  total: 1,
}

function stub(onRequest?: (url: string) => void) {
  vi.stubGlobal(
    'fetch',
    vi.fn(async (input: RequestInfo | URL) => {
      const url = typeof input === 'string' ? input : input.toString()
      onRequest?.(url)
      const body = url.includes('/datasets') ? DATASETS : { items: [], total: 0 }
      return new Response(JSON.stringify(body), {
        status: 200,
        headers: { 'content-type': 'application/json' },
      })
    }),
  )
}

const openPalette = async (user: ReturnType<typeof userEvent.setup>) => {
  await user.keyboard('{Meta>}k{/Meta}')
  return waitFor(() => screen.getByRole('combobox'))
}

beforeEach(() => vi.unstubAllGlobals())

it('Cmd+K ile acilir, Escape ile kapanir', async () => {
  stub()
  const user = userEvent.setup()
  renderWithProviders(<CommandPalette />)

  expect(screen.queryByRole('combobox')).not.toBeInTheDocument()
  await openPalette(user)

  await user.keyboard('{Escape}')
  await waitFor(() => expect(screen.queryByRole('combobox')).not.toBeInTheDocument())
})

it('sayfalari listeler ve ok tuslariyla gezilir', async () => {
  stub()
  const user = userEvent.setup()
  renderWithProviders(<CommandPalette />)
  await openPalette(user)

  const options = screen.getAllByRole('option')
  expect(options.length).toBeGreaterThan(5)
  expect(options[0]).toHaveAttribute('aria-selected', 'true')

  await user.keyboard('{ArrowDown}')
  await waitFor(() => {
    expect(screen.getAllByRole('option')[1]).toHaveAttribute('aria-selected', 'true')
  })
})

it('kisa sorguda sunucuya istek ATMAZ', async () => {
  const urls: string[] = []
  stub((url) => urls.push(url))
  const user = userEvent.setup()
  renderWithProviders(<CommandPalette />)
  await openPalette(user)

  urls.length = 0
  await user.type(screen.getByRole('combobox'), 'a')

  // One letter is below the threshold: the palette must not cause network traffic on every key.
  await waitFor(() => expect(screen.getAllByRole('option').length).toBeGreaterThan(0))
  expect(urls.filter((url) => url.includes('search='))).toHaveLength(0)
})

it('kapaliyken ve kisa sorguda HIC istek atmaz; limit=0 hic gonderilmez', async () => {
  // Old behaviour: the palette sat invisible on every page and sent 3 requests
  // with `limit=0`; the server answered all with 422 (nginx: 201 requests, all 422).
  const urls: string[] = []
  stub((url) => urls.push(url))
  const user = userEvent.setup()
  renderWithProviders(<CommandPalette />)

  // Closed palette: no request.
  await new Promise((resolve) => setTimeout(resolve, 350))
  expect(urls).toEqual([])

  // Open but empty/short query: no request.
  await openPalette(user)
  await user.type(screen.getByRole('combobox'), 's')
  await new Promise((resolve) => setTimeout(resolve, 350))
  expect(urls).toEqual([])

  // Long enough query: limited search requests, none with limit=0.
  await user.type(screen.getByRole('combobox'), 'iber')
  await waitFor(() => expect(urls.length).toBeGreaterThan(0))
  expect(urls.every((url) => url.includes('limit=5'))).toBe(true)
  expect(urls.some((url) => url.includes('limit=0'))).toBe(false)
  // One search round when typing stops (debounced): not 3 requests per key.
  expect(urls.filter((url) => url.includes('/projects')).length).toBeLessThanOrEqual(1)
})

it('kullanicinin kendi kayitlarini bulur', async () => {
  stub()
  const user = userEvent.setup()
  renderWithProviders(<CommandPalette />)
  await openPalette(user)

  await user.type(screen.getByRole('combobox'), 'siber')

  await waitFor(() => expect(screen.getByText('Siber Guvenlik Loglari')).toBeInTheDocument())
})

it('secili oge ekran okuyucuya bildirilir', async () => {
  stub()
  const user = userEvent.setup()
  renderWithProviders(<CommandPalette />)
  const input = await openPalette(user)

  expect(input).toHaveAttribute('aria-activedescendant')
  expect(input.getAttribute('aria-controls')).toBe('command-palette-list')
})

it('ust cubuktaki arama alani paleti acar', async () => {
  stub()
  const user = userEvent.setup()
  renderWithProviders(
    <>
      <GlobalSearchTrigger />
      <CommandPalette />
    </>,
  )

  expect(screen.queryByRole('combobox')).not.toBeInTheDocument()
  // The trigger is a BUTTON; the previous solution generated a fake KeyboardEvent.
  await user.click(screen.getByRole('button', { name: /ara|search/i }))

  await waitFor(() => expect(screen.getByRole('combobox')).toBeInTheDocument())
})

it('kisayol tetikleyicide ilan edilir', () => {
  stub()
  renderWithProviders(<GlobalSearchTrigger />)

  // Screen readers must know the shortcut; the kbd badge is only visual.
  expect(screen.getByRole('button')).toHaveAttribute('aria-keyshortcuts')
})

it('openCommandPalette() programatik olarak acar', async () => {
  stub()
  renderWithProviders(<CommandPalette />)

  openCommandPalette()

  await waitFor(() => expect(screen.getByRole('combobox')).toBeInTheDocument())
})

it('arama alaninda odak halkasi cizilmez', async () => {
  stub()
  const user = userEvent.setup()
  renderWithProviders(<CommandPalette />)
  const input = await openPalette(user)

  // The global `:focus-visible` rule draws a ring in the signal colour, and since
  // focus goes straight here on open, the search field looked like a "box inside
  // a box". The palette is already a modal dialog; where the focus is is not
  // unclear.
  expect(input.className).toContain('focus-visible:ring-0')
  expect(input.className).toContain('focus-visible:ring-offset-0')
})

it('listedeki secim yine de gorunur kalir', async () => {
  stub()
  const user = userEvent.setup()
  renderWithProviders(<CommandPalette />)
  await openPalette(user)

  // The ring was removed but the selection indicator was not: the user must
  // see what will happen when they press Enter.
  expect(screen.getAllByRole('option')[0]).toHaveAttribute('aria-selected', 'true')
})

it('bulunulan sayfanin eylemleri en ustte gelir ve calisir', async () => {
  const { useContextCommands } = await import('@/lib/paletteContext')
  stub()
  const ran = vi.fn()
  function VersionPageStub() {
    useContextCommands('test-page', [{ id: 'promote', label: 'Run the promotion gate', run: ran }])
    return null
  }
  const user = userEvent.setup()
  renderWithProviders(
    <>
      <VersionPageStub />
      <CommandPalette />
    </>,
  )
  await openPalette(user)

  const first = screen.getAllByRole('option')[0]
  expect(first).toHaveTextContent('Run the promotion gate')
  await user.keyboard('{Enter}')
  expect(ran).toHaveBeenCalledOnce()
})

it('sayfadan ayrilinca o sayfanin eylemleri palette kalmaz', async () => {
  const { useContextCommands, usePaletteContextStore } = await import('@/lib/paletteContext')
  stub()
  function PageStub() {
    useContextCommands('gone-page', [{ id: 'x', label: 'Stale action', run: () => undefined }])
    return null
  }
  const { rerender } = renderWithProviders(<PageStub />)
  expect(Object.keys(usePaletteContextStore.getState().owners)).toContain('gone-page')
  rerender(<></>)
  await waitFor(() =>
    expect(Object.keys(usePaletteContextStore.getState().owners)).not.toContain('gone-page'),
  )
})
