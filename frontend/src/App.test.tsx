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
 * Rota duzeyi davranislar: bilinmeyen adres (404) ve sekme basligi.
 *
 * Gercek hata (BUG-ui-4): `*` rotasi oturumlu kullaniciyi bile pazarlama
 * sayfasina atiyordu; `/app/yanlis-yol` yazan kisi "Giris yap" dugmesini
 * goruyordu. `document.title` ise hicbir sayfada degismiyordu (BUG-ui-15).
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
      // Sayfa verisi bu testlerin konusu degil: bilinmeyen uc 404 doner ve
      // sayfa kendi hata durumunu cizer.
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
    // Oturum sunucudan yuklenmez; test durumu dogrudan kurar.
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

describe('bilinmeyen adres, oturum acik', () => {
  it('/app altinda kabuk ICINDE 404 gosterir; landing sayfasina atmaz', async () => {
    signIn(true)
    renderApp(['/app/olmayan-bir-yol'])

    expect(
      await screen.findByRole('heading', { level: 1, name: en.notFound.title }),
    ).toBeInTheDocument()
    // Kabuk yerinde: ana menu ve 404 ayni anda gorunur.
    expect(screen.getByRole('navigation', { name: en.insights.nav.main })).toBeInTheDocument()
    expect(screen.getByText('/app/olmayan-bir-yol')).toBeInTheDocument()
    expect(screen.getByRole('link', { name: en.notFound.toDashboard })).toHaveAttribute(
      'href',
      '/app',
    )
    // Pazarlama sayfasinin basligi yok.
    expect(screen.queryByText(en.landing.heroTitle)).not.toBeInTheDocument()
    await waitFor(() => expect(document.title).toBe(`${en.notFound.title} · ${en.app.name}`))
  })

  it('ic ice bilinmeyen alt yol da kabuk icinde 404 olur', async () => {
    signIn(true)
    renderApp(['/app/runs/abc/fazladan'])
    expect(
      await screen.findByRole('heading', { level: 1, name: en.notFound.title }),
    ).toBeInTheDocument()
  })

  it('uygulama icinden gelindiyse "Geri" onceki sayfaya doner', async () => {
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

  it('dogrudan girilen adreste "Geri" yok (siteden cikarirdi)', async () => {
    signIn(true)
    renderApp(['/app/yanlis'])
    await screen.findByRole('heading', { level: 1, name: en.notFound.title })
    expect(screen.queryByRole('button', { name: en.notFound.back })).not.toBeInTheDocument()
  })

  it('komut paleti ipucu paleti acar', async () => {
    signIn(true)
    const user = userEvent.setup()
    renderApp(['/app/yanlis'])

    await user.click(
      await screen.findByRole('button', { name: new RegExp(en.notFound.openPalette) }),
    )
    expect(await screen.findByRole('dialog', { name: en.palette.title })).toBeInTheDocument()
  })

  it('kok duzeyde bilinmeyen adres panele donus sunar', async () => {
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

describe('bilinmeyen adres, oturum kapali', () => {
  it('kok duzeyde tek basina 404: ana sayfa ve giris baglantilari', async () => {
    signIn(false)
    renderApp(['/olmayan-sayfa'])

    expect(
      await screen.findByRole('heading', { level: 1, name: en.notFound.title }),
    ).toBeInTheDocument()
    expect(screen.getByRole('link', { name: en.notFound.home })).toHaveAttribute('href', '/')
    expect(screen.getByRole('link', { name: en.landing.cta })).toHaveAttribute('href', '/login')
    expect(screen.queryByText(en.landing.heroTitle)).not.toBeInTheDocument()
    // Kabuk yok: menu ve komut paleti ipucu cizilmez.
    expect(screen.queryByRole('navigation')).not.toBeInTheDocument()
    expect(
      screen.queryByRole('button', { name: new RegExp(en.notFound.openPalette) }),
    ).not.toBeInTheDocument()
  })

  it('/app altindaki adres once girise yonlendirir (davranis degismedi)', async () => {
    signIn(false)
    renderApp(['/app/olmayan'])
    expect(
      await screen.findByRole('heading', { level: 1, name: en.auth.loginTitle }),
    ).toBeInTheDocument()
    await waitFor(() => expect(document.title).toBe(`${en.auth.loginTitle} · ${en.app.name}`))
  })
})

describe('sekme basligi', () => {
  it('"Sayfa adi · Urun adi" bicimindedir ve dil degisince guncellenir', async () => {
    signIn(true)
    renderApp(['/app/runs'])
    await waitFor(() => expect(document.title).toBe(`${en.nav.runs} · ${en.app.name}`))

    await act(async () => {
      await i18n.changeLanguage('tr')
    })
    await waitFor(() => expect(document.title).toBe(`${tr.nav.runs} · ${tr.app.name}`))
  })

  it('karsilama sayfasi urun adini ve sloganini tasir', async () => {
    signIn(false)
    renderApp(['/'])
    await waitFor(() => expect(document.title).toBe(`${en.app.tagline} · ${en.app.name}`))
  })

  it('App.tsx icindeki HER rotanin bir basligi var ve anahtar iki dilde de tanimli', () => {
    const source = readFileSync(resolve(__dirname, 'App.tsx'), 'utf-8')
    const routes = [...source.matchAll(/<Route\b([\s\S]*?)\/?>/g)].map((match) => match[1])
    // Kabuk rotasi (/app) bir yerlesimdir; basligi alt rotalar verir.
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
