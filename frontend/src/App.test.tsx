import { QueryClientProvider } from '@tanstack/react-query'
import { act, render, screen, waitFor } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { readFileSync } from 'node:fs'
import { resolve } from 'node:path'
import { MemoryRouter } from 'react-router-dom'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import i18n from '@/i18n'
import { en } from '@/i18n/en'
import { tr } from '@/i18n/tr'
import { useAuthStore } from '@/store/auth'
import { createTestQueryClient } from '@/test/utils'
import { App } from './App'

/**
 * Route-level behaviour: unknown address (404) and tab title.
 *
 * Real bug (BUG-ui-4): the `*` route sent even a signed-in user to the
 * marketing page; someone typing `/app/yanlis-yol` saw the "Giris yap" (sign in)
 * button. `document.title` did not change on any page (BUG-ui-15).
 */

const USER = {
  id: 'u1',
  email: 'r@example.com',
  display_name: 'R',
  is_active: true,
  last_login_at: null,
  roles: ['researcher'],
}

const PULSE = {
  running_jobs: 0,
  queued_jobs: 0,
  pending_approvals: 0,
  queue_length: 0,
  disk: { used_percent: 40, threshold_percent: 85, over_threshold: false },
  vram: null,
}

function stubFetch() {
  vi.stubGlobal(
    'fetch',
    vi.fn(async (input: RequestInfo | URL) => {
      const url = typeof input === 'string' ? input : input.toString()
      let body: unknown = null
      if (url.includes('/dashboard/pulse')) body = PULSE
      else if (url.includes('/health/ready')) body = { status: 'ready', checks: { database: true } }
      else if (url.includes('/oidc')) body = { enabled: false, provider_name: '' }
      else if (url.includes('/projects')) body = { items: [], total: 0 }
      // Page data is not the subject of these tests: the unknown endpoint returns 404
      // and the page draws its own error state.
      if (body === null) {
        return new Response(JSON.stringify({ code: 'not_found', message: 'yok', detail: {} }), {
          status: 404,
          headers: { 'content-type': 'application/json' },
        })
      }
      return new Response(JSON.stringify(body), {
        status: 200,
        headers: { 'content-type': 'application/json' },
      })
    }),
  )
}

function signIn(signedIn: boolean) {
  useAuthStore.setState({
    user: signedIn ? (USER as never) : null,
    isReady: true,
    // The session is not loaded from the server; the test sets the state directly.
    loadSession: async () => {},
  })
}

function renderApp(entries: string[]) {
  return render(
    <QueryClientProvider client={createTestQueryClient()}>
      <MemoryRouter initialEntries={entries} initialIndex={entries.length - 1}>
        <App />
      </MemoryRouter>
    </QueryClientProvider>,
  )
}

beforeEach(() => {
  stubFetch()
  document.title = 'baslangic'
})

afterEach(async () => {
  vi.unstubAllGlobals()
  await act(async () => {
    await i18n.changeLanguage('en')
  })
})

describe('unknown address, signed in', () => {
  it('under /app shows the 404 INSIDE the shell; does not send to the landing page', async () => {
    signIn(true)
    renderApp(['/app/olmayan-bir-yol'])

    expect(
      await screen.findByRole('heading', { level: 1, name: en.notFound.title }),
    ).toBeInTheDocument()
    // Shell in place: the main menu and the 404 are visible at the same time.
    expect(screen.getByRole('navigation', { name: en.insights.nav.main })).toBeInTheDocument()
    expect(screen.getByText('/app/olmayan-bir-yol')).toBeInTheDocument()
    expect(screen.getByRole('link', { name: en.notFound.toDashboard })).toHaveAttribute(
      'href',
      '/app',
    )
    // The marketing page has no title.
    expect(screen.queryByText(en.landing.heroTitle)).not.toBeInTheDocument()
    await waitFor(() => expect(document.title).toBe(`${en.notFound.title} · ${en.app.name}`))
  })

  it('a nested unknown sub-path also gets the 404 inside the shell', async () => {
    signIn(true)
    renderApp(['/app/runs/abc/fazladan'])
    expect(
      await screen.findByRole('heading', { level: 1, name: en.notFound.title }),
    ).toBeInTheDocument()
  })

  it('when navigated from inside the app, "Back" returns to the previous page', async () => {
    signIn(true)
    const user = userEvent.setup()
    renderApp(['/app/runs', '/app/yanlis'])

    await user.click(await screen.findByRole('button', { name: en.notFound.back }))
    await waitFor(() =>
      expect(
        screen.queryByRole('heading', { level: 1, name: en.notFound.title }),
      ).not.toBeInTheDocument(),
    )
    await waitFor(() => expect(document.title).toBe(`${en.nav.runs} · ${en.app.name}`))
  })

  it('no "Back" on an address entered directly (it would leave the site)', async () => {
    signIn(true)
    renderApp(['/app/yanlis'])
    await screen.findByRole('heading', { level: 1, name: en.notFound.title })
    expect(screen.queryByRole('button', { name: en.notFound.back })).not.toBeInTheDocument()
  })

  it('the command palette hint opens the palette', async () => {
    signIn(true)
    const user = userEvent.setup()
    renderApp(['/app/yanlis'])

    await user.click(
      await screen.findByRole('button', { name: new RegExp(en.notFound.openPalette) }),
    )
    expect(await screen.findByRole('dialog', { name: en.palette.title })).toBeInTheDocument()
  })

  it('an unknown root-level address offers a way back to the dashboard', async () => {
    signIn(true)
    renderApp(['/olmayan'])
    expect(
      await screen.findByRole('heading', { level: 1, name: en.notFound.title }),
    ).toBeInTheDocument()
    expect(screen.getByRole('link', { name: en.notFound.toDashboard })).toHaveAttribute(
      'href',
      '/app',
    )
  })
})

describe('unknown address, signed out', () => {
  it('a standalone 404 at root level: links to the home page and sign-in', async () => {
    signIn(false)
    renderApp(['/olmayan-sayfa'])

    expect(
      await screen.findByRole('heading', { level: 1, name: en.notFound.title }),
    ).toBeInTheDocument()
    expect(screen.getByRole('link', { name: en.notFound.home })).toHaveAttribute('href', '/')
    expect(screen.getByRole('link', { name: en.landing.cta })).toHaveAttribute('href', '/login')
    expect(screen.queryByText(en.landing.heroTitle)).not.toBeInTheDocument()
    // No shell: the menu and the command palette hint are not drawn.
    expect(screen.queryByRole('navigation')).not.toBeInTheDocument()
    expect(
      screen.queryByRole('button', { name: new RegExp(en.notFound.openPalette) }),
    ).not.toBeInTheDocument()
  })

  it('an address under /app redirects to sign-in first (behavior unchanged)', async () => {
    signIn(false)
    renderApp(['/app/olmayan'])
    expect(
      await screen.findByRole('heading', { level: 1, name: en.auth.loginTitle }),
    ).toBeInTheDocument()
    await waitFor(() => expect(document.title).toBe(`${en.auth.loginTitle} · ${en.app.name}`))
  })
})

describe('tab title', () => {
  it('has the form "Page name · Product name" and updates when the language changes', async () => {
    signIn(true)
    renderApp(['/app/runs'])
    await waitFor(() => expect(document.title).toBe(`${en.nav.runs} · ${en.app.name}`))

    await act(async () => {
      await i18n.changeLanguage('tr')
    })
    await waitFor(() => expect(document.title).toBe(`${tr.nav.runs} · ${tr.app.name}`))
  })

  it('the landing page carries the product name and tagline', async () => {
    signIn(false)
    renderApp(['/'])
    await waitFor(() => expect(document.title).toBe(`${en.app.tagline} · ${en.app.name}`))
  })

  it('EVERY route in App.tsx has a title and the key is defined in both languages', () => {
    const source = readFileSync(resolve(__dirname, 'App.tsx'), 'utf-8')
    const routes = [...source.matchAll(/<Route\b([\s\S]*?)\/?>/g)].map((match) => match[1])
    // The shell route (/app) is a layout; its child routes set the title.
    const pages = routes.filter((attrs) => !/path="\/app"/.test(attrs))
    expect(pages.length).toBeGreaterThan(25)

    const read = (bundle: unknown, key: string) =>
      key
        .split('.')
        .reduce<unknown>((node, part) => (node as Record<string, unknown>)?.[part], bundle)
    const untitled: string[] = []
    const missing: string[] = []
    for (const attrs of pages) {
      const key = /titled\(\s*'([^']+)'/.exec(attrs)?.[1]
      if (!key) {
        untitled.push(attrs.trim().slice(0, 60))
        continue
      }
      if (typeof read(en, key) !== 'string' || typeof read(tr, key) !== 'string') missing.push(key)
    }
    expect(untitled).toEqual([])
    expect(missing).toEqual([])
  })
})
