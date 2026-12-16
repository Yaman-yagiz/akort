// @vitest-environment node
import { readdirSync } from 'node:fs'
import { resolve } from 'node:path'
import { build, type Rollup } from 'vite'
import { beforeAll, describe, expect, it } from 'vitest'

/**
 * Uretim derlemesinin parca (chunk) grafigi.
 *
 * Gercek hata (BUG-ui-12): `manualChunks` nesne bicimi `clsx`'i recharts
 * uzerinden `charts` parcasina cekti; giris parcasi `cn()` icin onu import
 * etti ve 417 KB'lik grafik parcasi /login dahil HER sayfada indi
 * (index.html onu modulepreload ediyordu). Bu test gercek bir derleme yapar
 * (diske yazmadan) ve giris zincirinde grafik kodu olmadigini sabitler.
 */

const root = resolve(__dirname, '..')
const CHART_MODULE =
  /[\\/]node_modules[\\/](recharts|recharts-scale|victory-vendor|d3-[a-z-]+)[\\/]/

let chunks: Rollup.OutputChunk[] = []
let html = ''

function byFile(fileName: string): Rollup.OutputChunk {
  const chunk = chunks.find((item) => item.fileName === fileName)
  if (!chunk) throw new Error(`parca yok: ${fileName}`)
  return chunk
}

/** Bir parcanin STATIK import kapanisi (tarayicinin hemen indirecegi her sey). */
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
  if (!chunk) throw new Error(`sayfa parcasi yok: ${name}`)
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

describe('uretim parcalari', () => {
  it('index.html grafik parcasini on-yuklemez', () => {
    expect(html).not.toBe('')
    const charts = chunks.filter(hasChartCode).map((chunk) => chunk.fileName)
    expect(charts.length).toBeGreaterThan(0)
    for (const file of charts) expect(html).not.toContain(file)
  })

  it('giris zincirinde grafik kodu yok', () => {
    const entry = chunks.filter((chunk) => chunk.isEntry)
    expect(entry).toHaveLength(1)
    const loaded = staticClosure(entry)
    expect(loaded.filter(hasChartCode).map((chunk) => chunk.fileName)).toEqual([])
  })

  it.each(['LandingPage', 'LoginPage', 'NotFoundPage'])('%s grafik parcasini yuklemez', (name) => {
    const loaded = staticClosure([...chunks.filter((chunk) => chunk.isEntry), pageChunk(name)])
    expect(loaded.filter(hasChartCode).map((chunk) => chunk.fileName)).toEqual([])
  })

  it('Turkce sozluk giris zincirinde degil; yalnizca secilince iner', () => {
    const isTurkish = (chunk: Rollup.OutputChunk) =>
      Object.keys(chunk.modules).some((id) => /[\\/]src[\\/]i18n[\\/]tr\.ts$/.test(id))
    const entry = chunks.filter((chunk) => chunk.isEntry)
    expect(staticClosure(entry).filter(isTurkish)).toEqual([])
    const turkish = chunks.filter(isTurkish)
    expect(turkish).toHaveLength(1)
    // Dinamik import ile ayri parcadir.
    expect(entry.some((chunk) => chunk.dynamicImports.includes(turkish[0].fileName))).toBe(true)
  })

  it('grafik parcasinda yalnizca grafik ekosistemi var (ortak yardimci yok)', () => {
    const charts = chunks.find((chunk) => chunk.name === 'charts')
    expect(charts).toBeDefined()
    const foreign = Object.keys(charts!.modules).filter(
      (id) => !id.includes('node_modules') || /[\\/]node_modules[\\/]clsx[\\/]/.test(id),
    )
    expect(foreign).toEqual([])
  })

  it('her sayfa kendi parcasinda (React.lazy); giris parcasina gomulu sayfa yok', () => {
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
