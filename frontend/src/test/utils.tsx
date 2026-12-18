import { vi } from 'vitest'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { render, type RenderOptions } from '@testing-library/react'
import type { ReactElement, ReactNode } from 'react'
import { MemoryRouter } from 'react-router-dom'

export function createTestQueryClient(): QueryClient {
  return new QueryClient({
    defaultOptions: {
      queries: { retry: false, gcTime: 0, staleTime: 0 },
      mutations: { retry: false },
    },
  })
}

export function renderWithProviders(
  ui: ReactElement,
  { route = '/', ...options }: RenderOptions & { route?: string } = {},
) {
  const client = createTestQueryClient()
  function Wrapper({ children }: { children: ReactNode }) {
    return (
      <QueryClientProvider client={client}>
        <MemoryRouter initialEntries={[route]}>{children}</MemoryRouter>
      </QueryClientProvider>
    )
  }
  return { client, ...render(ui, { wrapper: Wrapper, ...options }) }
}

/** Simple fetch mock: returns a response by path pattern. */
export function mockApi(routes: Record<string, unknown | ((body: unknown) => unknown)>) {
  return vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
    const url = typeof input === 'string' ? input : input.toString()
    const path = url.split('?')[0] ?? url
    const match = Object.keys(routes).find((pattern) => path.endsWith(pattern))
    if (!match) {
      return new Response(
        JSON.stringify({ code: 'not_found', message: 'bulunamadi', detail: {} }),
        { status: 404, headers: { 'content-type': 'application/json' } },
      )
    }
    const handler = routes[match]
    const body = init?.body ? JSON.parse(String(init.body)) : undefined
    const payload = typeof handler === 'function' ? handler(body) : handler
    return new Response(JSON.stringify(payload), {
      status: 200,
      headers: { 'content-type': 'application/json' },
    })
  })
}

/**
 * jsdom gives every element a size of 0, so a virtualized list (LogViewer) draws
 * no rows. Since @tanstack/react-virtual 3.14.34 the visible area is measured
 * with clientWidth/clientHeight and rows with offsetWidth/offsetHeight; both are
 * pinned. The returned function restores the stubs.
 */
export function stubElementSize(width: number, height: number): () => void {
  const spies = [
    vi.spyOn(HTMLElement.prototype, 'offsetWidth', 'get').mockReturnValue(width),
    vi.spyOn(HTMLElement.prototype, 'offsetHeight', 'get').mockReturnValue(height),
    vi.spyOn(Element.prototype, 'clientWidth', 'get').mockReturnValue(width),
    vi.spyOn(Element.prototype, 'clientHeight', 'get').mockReturnValue(height),
  ]
  return () => spies.forEach((spy) => spy.mockRestore())
}
