// @vitest-environment node
import { readdirSync } from 'node:fs'
import { resolve } from 'node:path'
import { build, type Rollup } from 'vite'
import { beforeAll, describe, expect, it } from 'vitest'

/**
 * Chunk graph of the production build.
 *
 * Real bug (BUG-ui-12): the object form of `manualChunks` pulled `clsx` into
 * the `charts` chunk through recharts; the entry chunk imported it for `cn()`
 * and the 417 KB chart chunk was downloaded on EVERY page, /login included
 * (index.html modulepreloaded it). This test runs a real build (without
 * writing to disk) and pins that the entry chain contains no chart code.
 */

const root = resolve(__dirname, '..')
const CHART_MODULE =
  /[\\/]node_modules[\\/](recharts|recharts-scale|victory-vendor|d3-[a-z-]+)[\\/]/

let chunks: Rollup.OutputChunk[] = []
let html = ''

function byFile(fileName: string): Rollup.OutputChunk {
  const chunk = chunks.find((item) => item.fileName === fileName)
  if (!chunk) throw new Error(`no chunk: ${fileName}`)
  return chunk
}

/** The STATIC import closure of a chunk (everything the browser downloads right away). */
function staticClosure(start: Rollup.OutputChunk[]): Rollup.OutputChunk[] {
  const seen = new Map<string, Rollup.OutputChunk>()
  const stack = [...start]
  while (stack.length) {
    const chunk = stack.pop()!
    if (seen.has(chunk.fileName)) continue
    seen.set(chunk.fileName, chunk)
    stack.push(...chunk.imports.map(byFile))
  }
  return [...seen.values()]
}

const hasChartCode = (chunk: Rollup.OutputChunk) =>
  Object.keys(chunk.modules).some((id) => CHART_MODULE.test(id))

function pageChunk(name: string): Rollup.OutputChunk {
  const chunk = chunks.find((item) => item.facadeModuleId?.endsWith(`/src/pages/${name}.tsx`))
  if (!chunk) throw new Error(`no page chunk: ${name}`)
  return chunk
}

beforeAll(async () => {
  const previous = process.env.NODE_ENV
  process.env.NODE_ENV = 'production'
  try {
    const result = (await build({
      root,
      configFile: resolve(root, 'vite.config.ts'),
      mode: 'production',
      logLevel: 'silent',
      build: { write: false },
    })) as Rollup.RollupOutput
    chunks = result.output.filter((item): item is Rollup.OutputChunk => item.type === 'chunk')
    const index = result.output.find((item) => item.fileName === 'index.html')
    html = index && index.type === 'asset' ? String(index.source) : ''
  } finally {
    process.env.NODE_ENV = previous
  }
}, 180_000)

describe('production chunks', () => {
  it('index.html does not preload the chart chunk', () => {
    expect(html).not.toBe('')
    const charts = chunks.filter(hasChartCode).map((chunk) => chunk.fileName)
    expect(charts.length).toBeGreaterThan(0)
    for (const file of charts) expect(html).not.toContain(file)
  })

  it('no chart code in the entry chain', () => {
    const entry = chunks.filter((chunk) => chunk.isEntry)
    expect(entry).toHaveLength(1)
    const loaded = staticClosure(entry)
    expect(loaded.filter(hasChartCode).map((chunk) => chunk.fileName)).toEqual([])
  })

  it.each(['LandingPage', 'LoginPage', 'NotFoundPage'])(
    '%s does not load the chart chunk',
    (name) => {
      const loaded = staticClosure([...chunks.filter((chunk) => chunk.isEntry), pageChunk(name)])
      expect(loaded.filter(hasChartCode).map((chunk) => chunk.fileName)).toEqual([])
    },
  )

  it('the Turkish dictionary is not in the entry chain; it loads only when selected', () => {
    const isTurkish = (chunk: Rollup.OutputChunk) =>
      Object.keys(chunk.modules).some((id) => /[\\/]src[\\/]i18n[\\/]tr\.ts$/.test(id))
    const entry = chunks.filter((chunk) => chunk.isEntry)
    expect(staticClosure(entry).filter(isTurkish)).toEqual([])
    const turkish = chunks.filter(isTurkish)
    expect(turkish).toHaveLength(1)
    // A dynamic import makes it a separate chunk.
    expect(entry.some((chunk) => chunk.dynamicImports.includes(turkish[0].fileName))).toBe(true)
  })

  it('the chart chunk holds only the chart ecosystem (no shared helpers)', () => {
    const charts = chunks.find((chunk) => chunk.name === 'charts')
    expect(charts).toBeDefined()
    const foreign = Object.keys(charts!.modules).filter(
      (id) => !id.includes('node_modules') || /[\\/]node_modules[\\/]clsx[\\/]/.test(id),
    )
    expect(foreign).toEqual([])
  })

  it('every page is in its own chunk (React.lazy); no page is bundled into the entry chunk', () => {
    const pages = readdirSync(resolve(root, 'src/pages')).filter((file) =>
      /^[A-Z]\w+Page\.tsx$/.test(file),
    )
    expect(pages.length).toBeGreaterThan(20)
    const entryModules = chunks
      .filter((chunk) => chunk.isEntry)
      .flatMap((chunk) => Object.keys(chunk.modules))
    const inlined = pages.filter((file) =>
      entryModules.some((id) => id.endsWith(`/src/pages/${file}`)),
    )
    expect(inlined).toEqual([])
  })
})
