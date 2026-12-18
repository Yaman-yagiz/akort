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
 * Real bug (BUG-ui-5): `/app/runs/not-a-uuid` got a 422 from the server and
 * the page showed "Beklenmeyen bir hata olustu / Gonderilen veri gecerli degil" +
 * "Tekrar dene". An invalid id means "not found"; retrying never helps,
 * going back to the list does.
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
  it('invalid id (422, path): not found + back to the list, NO retry', () => {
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

  it('404: a model version goes back to the Models list', () => {
    renderWithProviders(<PageError error={notFound} onRetry={vi.fn()} />, {
      route: '/app/models/versions/yok',
    })
    expect(screen.getByText(en.errors.not_found)).toBeInTheDocument()
    expect(screen.getByRole('link', { name: `Back to ${en.nav.models}` })).toHaveAttribute(
      'href',
      '/app/models',
    )
  })

  it('a 404 on the list itself goes back to the dashboard', () => {
    renderWithProviders(<PageError error={notFound} />, { route: '/app/runs' })
    expect(screen.getByRole('link', { name: en.notFound.toDashboard })).toHaveAttribute(
      'href',
      '/app',
    )
  })

  it('also renders outside the router (without links)', () => {
    render(<PageError error={notFound} />)
    expect(screen.getByText(en.errors.not_found)).toBeInTheDocument()
    expect(screen.queryByRole('link')).not.toBeInTheDocument()
  })

  it('403: forbidden + server reason, no retry (unchanged)', () => {
    renderWithProviders(<PageError error={forbidden} onRetry={vi.fn()} />, { route: '/app/runs/x' })
    expect(screen.getByText(en.errors.forbidden)).toBeInTheDocument()
    expect(screen.getByText('Bu projede yetkiniz yok.')).toBeInTheDocument()
    expect(screen.queryByRole('button', { name: en.app.retry })).not.toBeInTheDocument()
    expect(screen.queryByRole('link')).not.toBeInTheDocument()
  })

  it('5xx: unexpected error + retry (unchanged)', async () => {
    const onRetry = vi.fn()
    const user = userEvent.setup()
    renderWithProviders(<PageError error={serverError} onRetry={onRetry} />, {
      route: '/app/runs/x',
    })
    // internal_error's server text is generic; the localized title is written once.
    expect(screen.getAllByText(en.errors.unknown)).toHaveLength(1)
    await user.click(screen.getByRole('button', { name: en.app.retry }))
    expect(onRetry).toHaveBeenCalledTimes(1)
  })

  it('5xx: a non-generic server message stays as the description', () => {
    const specific = new ApiError(503, {
      code: 'app_error',
      message: 'Nesne deposuna ulasilamiyor.',
      detail: {},
    })
    renderWithProviders(<PageError error={specific} onRetry={vi.fn()} />)
    expect(screen.getByText(en.errors.unknown)).toBeInTheDocument()
    expect(screen.getByText('Nesne deposuna ulasilamiyor.')).toBeInTheDocument()
  })

  it('when shown in place of the page the heading is an h1 (asPage)', () => {
    renderWithProviders(<PageError error={serverError} onRetry={vi.fn()} asPage />)
    expect(screen.getByRole('heading', { level: 1, name: en.errors.unknown })).toBeInTheDocument()
  })

  it('inside a list (default) adds no page heading', () => {
    renderWithProviders(<PageError error={serverError} onRetry={vi.fn()} />)
    expect(screen.queryByRole('heading', { level: 1 })).toBeNull()
  })

  it('network error: could not reach the server + retry (unchanged)', () => {
    renderWithProviders(<PageError error={new TypeError('Failed to fetch')} onRetry={vi.fn()} />)
    expect(screen.getByText(en.errors.network)).toBeInTheDocument()
    expect(screen.getByRole('button', { name: en.app.retry })).toBeInTheDocument()
  })

  it('a 422 without details is not treated as not found', () => {
    const bare = new ApiError(422, { code: 'validation_error', message: 'x', detail: {} })
    renderWithProviders(<PageError error={bare} onRetry={vi.fn()} />, { route: '/app/runs/x' })
    expect(screen.queryByText(en.errors.not_found)).not.toBeInTheDocument()
    expect(screen.getByText(en.errors.validation_error)).toBeInTheDocument()
  })

  it('a non-path 422: says invalid data, not "unexpected"', () => {
    renderWithProviders(<PageError error={queryError} onRetry={vi.fn()} />, { route: '/app/runs' })
    expect(screen.getByText(en.errors.validation_error)).toBeInTheDocument()
    expect(screen.queryByText(en.errors.unknown)).not.toBeInTheDocument()
    expect(screen.queryByText(en.errors.not_found)).not.toBeInTheDocument()
  })
})

describe('run detail, invalid id (end to end)', () => {
  it('/app/runs/not-a-uuid shows "not found" and a link to Trainings', async () => {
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
