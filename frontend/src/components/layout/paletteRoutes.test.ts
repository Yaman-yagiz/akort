import { readFileSync } from 'node:fs'
import { resolve } from 'node:path'
import { describe, expect, it } from 'vitest'

/**
 * Komut paletinin gittigi her adres gercek bir rota olmali.
 *
 * Gercek hata: "Yeni egitim" eylemi `/app/training/new` adresine gidiyordu;
 * rota `/app/runs/new`. Bilinmeyen adres `*` rotasina dusup kullaniciyi
 * sessizce karsilama sayfasina atiyordu. Elle tutulan iki liste (rotalar ve
 * palet) birbirinden habersiz ayrisir; bu test onlari baglar.
 *
 * Menu yapisi `navigation.ts` icine tasindi; kabuk (AppShell) ve menu
 * birlikte "yan menu" sayilir. Klavye kisayollari da ayni rotalara gider.
 */
const root = resolve(__dirname, '../..')
const app = readFileSync(resolve(root, 'App.tsx'), 'utf-8')
const palette = readFileSync(resolve(root, 'components/layout/CommandPalette.tsx'), 'utf-8')
const shell = [
  readFileSync(resolve(root, 'components/layout/AppShell.tsx'), 'utf-8'),
  readFileSync(resolve(root, 'components/layout/navigation.ts'), 'utf-8'),
  readFileSync(resolve(root, 'components/layout/ProjectSwitcher.tsx'), 'utf-8'),
].join('\n')
const shortcuts = readFileSync(resolve(root, 'lib/shortcuts.ts'), 'utf-8')

const routes = [...app.matchAll(/path="([^"]+)"/g)]
  .map((match) => match[1])
  .filter((path) => path !== '*' && path !== '/' && path !== '/login')
  .map((path) => (path === '/app' ? '/app' : `/app/${path}`))

function resolves(target: string): boolean {
  return routes.some((route) => {
    const pattern = new RegExp(`^${route.replace(/:[A-Za-z]+/g, '[^/]+')}$`)
    return pattern.test(target)
  })
}

function targets(source: string): string[] {
  const literal = [...source.matchAll(/['`](\/app[^'`$]*)(\$\{[^}]+\})?['`]/g)].map((match) =>
    match[2] ? `${match[1]}x` : match[1],
  )
  return [...new Set(literal)]
}

describe('palet ve menu adresleri', () => {
  it('komut paletinin her hedefi tanimli bir rotadir', () => {
    const missing = targets(palette).filter((target) => !resolves(target))
    expect(missing).toEqual([])
  })

  it('yan menunun her ogesi tanimli bir rotadir', () => {
    const missing = targets(shell).filter((target) => !resolves(target))
    expect(missing).toEqual([])
  })

  it('yan menudeki her sayfa palette de var', () => {
    const inPalette = new Set(targets(palette))
    const menu = [...shell.matchAll(/to: '(\/app[^']*)'/g)].map((match) => match[1])
    // Bos bir liste testi sessizce gecirirdi: menu gercekten okunmali.
    expect(menu.length).toBeGreaterThan(8)
    expect(menu.filter((target) => !inPalette.has(target))).toEqual([])
  })

  it('her klavye kisayolu tanimli bir rotaya gider', () => {
    const missing = targets(shortcuts).filter((target) => !resolves(target))
    expect(targets(shortcuts).length).toBeGreaterThan(8)
    expect(missing).toEqual([])
  })
})
