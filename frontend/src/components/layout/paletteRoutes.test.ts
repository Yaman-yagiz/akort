import { readFileSync } from 'node:fs'
import { resolve } from 'node:path'
import { describe, expect, it } from 'vitest'

/**
 * Every address the command palette goes to must be a real route.
 *
 * Real bug: the "Yeni egitim" (new training) action went to `/app/training/new`;
 * the route is `/app/runs/new`. The unknown address fell to the `*` route and
 * silently sent the user to the landing page. Two hand-kept lists (routes and
 * palette) drift apart without knowing about each other; this test ties them.
 *
 * The menu structure moved into `navigation.ts`; the shell (AppShell) and the menu
 * together count as the "side menu". Keyboard shortcuts go to the same routes too.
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

describe('palette and menu addresses', () => {
  it('every command palette target is a defined route', () => {
    const missing = targets(palette).filter((target) => !resolves(target))
    expect(missing).toEqual([])
  })

  it('every side menu item is a defined route', () => {
    const missing = targets(shell).filter((target) => !resolves(target))
    expect(missing).toEqual([])
  })

  it('every page in the side menu is also in the palette', () => {
    const inPalette = new Set(targets(palette))
    const menu = [...shell.matchAll(/to: '(\/app[^']*)'/g)].map((match) => match[1])
    // An empty list would silently pass the test: the menu must really be read.
    expect(menu.length).toBeGreaterThan(8)
    expect(menu.filter((target) => !inPalette.has(target))).toEqual([])
  })

  it('every keyboard shortcut goes to a defined route', () => {
    const missing = targets(shortcuts).filter((target) => !resolves(target))
    expect(targets(shortcuts).length).toBeGreaterThan(8)
    expect(missing).toEqual([])
  })
})
