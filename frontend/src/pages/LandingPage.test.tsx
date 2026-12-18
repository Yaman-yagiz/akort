import { screen } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'
import LandingPage from './LandingPage'
import i18n from '@/i18n'
import { findRawKeys } from '@/test/rawKeys'
import { renderWithProviders } from '@/test/utils'

const t = (key: string, options?: Record<string, unknown>) => i18n.t(key, options)

const json = (body: unknown, status = 200) =>
  new Response(JSON.stringify(body), { status, headers: { 'content-type': 'application/json' } })

/** `/health/ready` returns the test's response, `/health` (liveness) the docs flag. */
function stubHealth(response: () => Promise<Response>, apiDocs = true) {
  const fetch = vi.fn(async (input: RequestInfo | URL) =>
    String(input) === '/health'
      ? json({ status: 'ok', app: 'Akort', api_docs: apiDocs })
      : response(),
  )
  vi.stubGlobal('fetch', fetch)
  return fetch
}

describe('Tanitim sayfasi', () => {
  afterEach(() => vi.unstubAllGlobals())

  it('canli durum her kontrolu kendi rozetiyle gosterir; giris baglantilari girise gider', async () => {
    const fetch = stubHealth(
      async () =>
        new Response(
          JSON.stringify({ status: 'degraded', checks: { database: true, redis: false } }),
          {
            status: 503,
            headers: { 'content-type': 'application/json' },
          },
        ),
    )
    renderWithProviders(<LandingPage />)
    expect(await screen.findByText('database')).toBeInTheDocument()
    expect(screen.getByText('redis')).toBeInTheDocument()
    expect(screen.queryByText(t('app.loading'))).toBeNull()
    expect(fetch).toHaveBeenCalledWith('/health/ready')

    const signIn = screen.getAllByRole('link', { name: t('landing.cta') })
    expect(signIn).toHaveLength(2)
    for (const link of signIn) expect(link).toHaveAttribute('href', '/login')
    expect(await screen.findByRole('link', { name: t('settings.apiDocs') })).toHaveAttribute(
      'href',
      '/api/docs',
    )
    expect(findRawKeys()).toEqual([])
  })

  it('belgeler kapaliysa (prod) API dokumantasyonu baglantisi gosterilmez', async () => {
    const fetch = stubHealth(
      async () => json({ status: 'ready', checks: { database: true } }),
      false,
    )
    renderWithProviders(<LandingPage />)
    expect(await screen.findByText('database')).toBeInTheDocument()
    await vi.waitFor(() => expect(fetch).toHaveBeenCalledWith('/health'))
    expect(screen.queryByRole('link', { name: t('settings.apiDocs') })).toBeNull()
  })

  it('saglik ucuna ulasilamazsa "yukleniyor"da takili kalmaz, ulasilamadigini soyler', async () => {
    stubHealth(async () => {
      throw new TypeError('Failed to fetch')
    })
    renderWithProviders(<LandingPage />)
    expect(await screen.findByText(t('landing.statusUnreachable'))).toBeInTheDocument()
    expect(screen.queryByText(t('app.loading'))).toBeNull()
  })

  it('beklenmeyen yanit bicimi de ulasilamaz sayilir, sayfa calismaya devam eder', async () => {
    stubHealth(
      async () =>
        new Response('<html>502 Bad Gateway</html>', {
          status: 502,
          headers: { 'content-type': 'text/html' },
        }),
    )
    renderWithProviders(<LandingPage />)
    expect(await screen.findByText(t('landing.statusUnreachable'))).toBeInTheDocument()
    expect(screen.getByText(t('landing.heroTitle'))).toBeInTheDocument()
  })
})
