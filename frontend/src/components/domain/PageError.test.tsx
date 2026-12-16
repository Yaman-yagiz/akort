import { QueryClientProvider } from '@tanstack/react-query'
import { render, screen } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { MemoryRouter, Route, Routes } from 'react-router-dom'
import { afterEach, describe, expect, it, vi } from 'vitest'
import { en } from '@/i18n/en'
import { ApiError } from '@/lib/api'
import { useAuthStore } from '@/store/auth'
import { createTestQueryClient, renderWithProviders } from '@/test/utils'
import { PageError } from './PageError'

/**
 * Gercek hata (BUG-ui-5): `/app/runs/not-a-uuid` sunucudan 422 aliyor ve
 * sayfa "Beklenmeyen bir hata olustu / Gonderilen veri gecerli degil" +
 * "Tekrar dene" gosteriyordu. Gecersiz kimlik "bulunamadi" demektir; tekrar
 * denemek hicbir zaman ise yaramaz, listeye donmek yarar.
 */

const pathError = new ApiError(422, {
  code: 'validation_error',
  message: 'Gonderilen veri gecerli degil.',
  detail: {
    errors: [
      { loc: ['path', 'job_id'], msg: 'Input should be a valid UUID', type: 'uuid_parsing' },
    ],
  },
})
const queryError = new ApiError(422, {
  code: 'validation_error',
  message: 'Gonderilen veri gecerli degil.',
  detail: { errors: [{ loc: ['query', 'limit'], msg: 'too small', type: 'greater_than' }] },
})
const notFound = new ApiError(404, { code: 'not_found', message: 'bulunamadi', detail: {} })
const forbidden = new ApiError(403, {
  code: 'forbidden',
  message: 'Bu projede yetkiniz yok.',
  detail: {},
})
const serverError = new ApiError(500, {
  code: 'internal_error',
  message: 'Sunucu hatasi',
  detail: {},
})

afterEach(() => vi.unstubAllGlobals())

describe('PageError', () => {
  it('gecersiz kimlik (422, path): bulunamadi + listeye donus, tekrar dene YOK', () => {
    const onRetry = vi.fn()
    renderWithProviders(<PageError error={pathError} onRetry={onRetry} />, {
      route: '/app/runs/not-a-uuid',
    })
    expect(screen.getByText(en.errors.not_found)).toBeInTheDocument()
    expect(screen.getByText(en.errors.notFoundHint)).toBeInTheDocument()
    expect(screen.queryByText(en.errors.unknown)).not.toBeInTheDocument()
    expect(screen.queryByText(en.errors.validation_error)).not.toBeInTheDocument()
    expect(screen.queryByRole('button', { name: en.app.retry })).not.toBeInTheDocument()
    expect(screen.getByRole('link', { name: `Back to ${en.nav.runs}` })).toHaveAttribute(
      'href',
      '/app/runs',
    )
  })

  it('404: model versiyonu Modeller listesine doner', () => {
    renderWithProviders(<PageError error={notFound} onRetry={vi.fn()} />, {
      route: '/app/models/versions/yok',
    })
    expect(screen.getByText(en.errors.not_found)).toBeInTheDocument()
    expect(screen.getByRole('link', { name: `Back to ${en.nav.models}` })).toHaveAttribute(
      'href',
      '/app/models',
    )
  })

  it('listenin kendisinde 404 panele doner', () => {
    renderWithProviders(<PageError error={notFound} />, { route: '/app/runs' })
    expect(screen.getByRole('link', { name: en.notFound.toDashboard })).toHaveAttribute(
      'href',
      '/app',
    )
  })

  it('yonlendirici disinda da cizilir (baglantisiz)', () => {
    render(<PageError error={notFound} />)
    expect(screen.getByText(en.errors.not_found)).toBeInTheDocument()
    expect(screen.queryByRole('link')).not.toBeInTheDocument()
  })

  it('403: yetkisiz + sunucu nedeni, tekrar dene yok (degismedi)', () => {
    renderWithProviders(<PageError error={forbidden} onRetry={vi.fn()} />, { route: '/app/runs/x' })
    expect(screen.getByText(en.errors.forbidden)).toBeInTheDocument()
    expect(screen.getByText('Bu projede yetkiniz yok.')).toBeInTheDocument()
    expect(screen.queryByRole('button', { name: en.app.retry })).not.toBeInTheDocument()
    expect(screen.queryByRole('link')).not.toBeInTheDocument()
  })

  it('5xx: beklenmeyen hata + tekrar dene (degismedi)', async () => {
    const onRetry = vi.fn()
    const user = userEvent.setup()
    renderWithProviders(<PageError error={serverError} onRetry={onRetry} />, {
      route: '/app/runs/x',
    })
    // internal_error'un sunucu metni geneldir; yerellestirilmis baslik bir kez yazilir.
    expect(screen.getAllByText(en.errors.unknown)).toHaveLength(1)
    await user.click(screen.getByRole('button', { name: en.app.retry }))
    expect(onRetry).toHaveBeenCalledTimes(1)
  })

  it('5xx: genel olmayan sunucu mesaji aciklama olarak kalir', () => {
    const specific = new ApiError(503, {
      code: 'app_error',
      message: 'Nesne deposuna ulasilamiyor.',
      detail: {},
    })
    renderWithProviders(<PageError error={specific} onRetry={vi.fn()} />)
    expect(screen.getByText(en.errors.unknown)).toBeInTheDocument()
    expect(screen.getByText('Nesne deposuna ulasilamiyor.')).toBeInTheDocument()
  })

  it('sayfanin yerine gosterildiginde baslik h1 olur (asPage)', () => {
    renderWithProviders(<PageError error={serverError} onRetry={vi.fn()} asPage />)
    expect(screen.getByRole('heading', { level: 1, name: en.errors.unknown })).toBeInTheDocument()
  })

  it('liste icinde (varsayilan) sayfa basligi eklemez', () => {
    renderWithProviders(<PageError error={serverError} onRetry={vi.fn()} />)
    expect(screen.queryByRole('heading', { level: 1 })).toBeNull()
  })

  it('ag hatasi: sunucuya ulasilamadi + tekrar dene (degismedi)', () => {
    renderWithProviders(<PageError error={new TypeError('Failed to fetch')} onRetry={vi.fn()} />)
    expect(screen.getByText(en.errors.network)).toBeInTheDocument()
    expect(screen.getByRole('button', { name: en.app.retry })).toBeInTheDocument()
  })

  it('ayrintisiz 422 bulunamadi sayilmaz', () => {
    const bare = new ApiError(422, { code: 'validation_error', message: 'x', detail: {} })
    renderWithProviders(<PageError error={bare} onRetry={vi.fn()} />, { route: '/app/runs/x' })
    expect(screen.queryByText(en.errors.not_found)).not.toBeInTheDocument()
    expect(screen.getByText(en.errors.validation_error)).toBeInTheDocument()
  })

  it('yol disi 422: "beklenmeyen" degil, gecersiz veri der', () => {
    renderWithProviders(<PageError error={queryError} onRetry={vi.fn()} />, { route: '/app/runs' })
    expect(screen.getByText(en.errors.validation_error)).toBeInTheDocument()
    expect(screen.queryByText(en.errors.unknown)).not.toBeInTheDocument()
    expect(screen.queryByText(en.errors.not_found)).not.toBeInTheDocument()
  })
})

describe('kosu ayrintisi, gecersiz kimlik (uctan uca)', () => {
  it('/app/runs/not-a-uuid "bulunamadi" ve Egitimler baglantisi gosterir', async () => {
    useAuthStore.setState({
      user: {
        id: 'u1',
        email: 'a@b.c',
        display_name: 'A',
        is_active: true,
        last_login_at: null,
        roles: ['researcher'],
      } as never,
      isReady: true,
    })
    vi.stubGlobal(
      'fetch',
      vi.fn(
        async () =>
          new Response(
            JSON.stringify({
              code: 'validation_error',
              message: 'Gonderilen veri gecerli degil.',
              detail: { errors: [{ loc: ['path', 'job_id'], msg: 'x', type: 'uuid_parsing' }] },
            }),
            { status: 422, headers: { 'content-type': 'application/json' } },
          ),
      ),
    )
    const { default: RunDetailPage } = await import('@/pages/RunDetailPage')
    render(
      <QueryClientProvider client={createTestQueryClient()}>
        <MemoryRouter initialEntries={['/app/runs/not-a-uuid']}>
          <Routes>
            <Route path="/app/runs/:jobId" element={<RunDetailPage />} />
          </Routes>
        </MemoryRouter>
      </QueryClientProvider>,
    )
    expect(await screen.findByText(en.errors.not_found)).toBeInTheDocument()
    expect(screen.getByRole('link', { name: `Back to ${en.nav.runs}` })).toBeInTheDocument()
    expect(screen.queryByRole('button', { name: en.app.retry })).not.toBeInTheDocument()
  })
})
