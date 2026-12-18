import { QueryClientProvider } from '@tanstack/react-query'
import { render, screen } from '@testing-library/react'
import { readdirSync, readFileSync } from 'node:fs'
import { resolve } from 'node:path'
import type { ComponentType } from 'react'
import { MemoryRouter, Route, Routes } from 'react-router-dom'
import { beforeEach, describe, expect, it, vi } from 'vitest'
import { useAuthStore } from '@/store/auth'
import { createTestQueryClient } from '@/test/utils'

/**
 * Detail pages used the `if (isLoading || !kayit) return <Yukleniyor/>`
 * pattern: when the record failed with 404 the user saw a skeleton spinning
 * FOREVER. These tests pin that the error is named and that a new page
 * does not repeat the same pattern.
 */

const DETAIL_PAGES: Array<[string, string, string]> = [
  ['ModelVersionPage', '/app/models/versions/:versionId', '/app/models/versions/yok'],
  ['RunDetailPage', '/app/runs/:jobId', '/app/runs/yok'],
  ['DatasetDetailPage', '/app/datasets/:datasetId', '/app/datasets/yok'],
  ['EvaluationDetailPage', '/app/evaluations/:evalRunId', '/app/evaluations/yok'],
]

beforeEach(() => {
  vi.unstubAllGlobals()
  vi.stubGlobal(
    'fetch',
    vi.fn(
      async () =>
        new Response(JSON.stringify({ code: 'not_found', message: 'bulunamadi', detail: {} }), {
          status: 404,
          headers: { 'content-type': 'application/json' },
        }),
    ),
  )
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
})

describe('missing record', () => {
  it.each(DETAIL_PAGES)(
    '%s says "not found" instead of a spinning skeleton',
    async (name, path, url) => {
      const module = (await import(`./${name}.tsx`)) as { default: ComponentType }
      const Page = module.default
      render(
        <QueryClientProvider client={createTestQueryClient()}>
          <MemoryRouter initialEntries={[url]}>
            <Routes>
              <Route path={path} element={<Page />} />
            </Routes>
          </MemoryRouter>
        </QueryClientProvider>,
      )
      expect(await screen.findByText('Record not found.')).toBeInTheDocument()
    },
  )
})

describe('loading pattern', () => {
  it('every page that shows a spinning skeleton for a missing record checks the error first', () => {
    const dir = resolve(__dirname)
    const offenders: string[] = []
    for (const file of readdirSync(dir).filter((name) => /Page\.tsx$/.test(name))) {
      const lines = readFileSync(resolve(dir, file), 'utf-8').split('\n')
      lines.forEach((line, index) => {
        // `if (... !kayit) return <LoadingPanel` : endless skeleton if the record never comes.
        if (!/if \(.*!\w+\)\s*return <LoadingPanel/.test(line)) return
        // Also catch a `return (<PageError ... />)` block split over several lines.
        const before = lines.slice(Math.max(0, index - 10), index).join('\n')
        if (!before.includes('PageError')) offenders.push(`${file}:${index + 1}`)
      })
    }
    expect(offenders).toEqual([])
  })
})
