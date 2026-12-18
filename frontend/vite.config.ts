import { readFileSync } from 'node:fs'
import path from 'node:path'
import react from '@vitejs/plugin-react'
import { defineConfig } from 'vite'

/**
 * Chunk assignment.
 *
 * The object form used to be used (`charts: ['recharts']`). With the object
 * form Rollup pulls ALL dependencies of the package into that chunk: `clsx`
 * landed in the `charts` chunk through recharts, the entry chunk imported it
 * for `cn()` and the 417 KB chart chunk was downloaded on every page, /login
 * included.
 *
 * Now only the chart ecosystem (recharts, d3-*, victory-vendor and the
 * helpers only they use) goes to `charts`; small shared dependencies the app
 * also uses (clsx, @babel/runtime) are explicitly assigned to `vendor`. The
 * remaining packages are left to Rollup's default splitting (e.g. lucide
 * icons are downloaded only with the page that uses them).
 * See src/test/chunks.test.ts: the entry chain must not load the chart chunk.
 */
const CHART_PACKAGES = new RegExp(
  '[\\\\/]node_modules[\\\\/](' +
    [
      'recharts',
      'recharts-scale',
      'react-smooth',
      'victory-vendor',
      'd3-[a-z-]+',
      'internmap',
      'decimal\\.js-light',
      'lodash',
      'eventemitter3',
      'tiny-invariant',
      'fast-equals',
      'react-transition-group',
      'dom-helpers',
      'prop-types',
      'react-is',
    ].join('|') +
    ')[\\\\/]',
)
const VENDOR_PACKAGES = new RegExp(
  '[\\\\/]node_modules[\\\\/](' +
    [
      'react',
      'react-dom',
      'scheduler',
      'react-router',
      'react-router-dom',
      '@remix-run[\\\\/]router',
      'clsx',
      '@babel[\\\\/]runtime',
    ].join('|') +
    ')[\\\\/]',
)
const QUERY_PACKAGES = /[\\/]node_modules[\\/]@tanstack[\\/](react-query|query-core)[\\/]/

export function chunkFor(id: string): string | undefined {
  if (CHART_PACKAGES.test(id)) return 'charts'
  if (QUERY_PACKAGES.test(id)) return 'query'
  if (VENDOR_PACKAGES.test(id)) return 'vendor'
  return undefined
}

// Vite was chosen over Next.js (see docs/ADR/0001-vite-yerine-nextjs.md):
// there is no SSR/SEO need; the product is an SPA running on a closed network.
// The version shown in Settings comes from package.json, so a release changes it in one place.
const appVersion: string = JSON.parse(
  readFileSync(path.resolve(__dirname, 'package.json'), 'utf-8'),
).version

export default defineConfig({
  plugins: [react()],
  define: { __APP_VERSION__: JSON.stringify(appVersion) },
  resolve: {
    alias: { '@': path.resolve(__dirname, './src') },
  },
  server: {
    port: 5173,
    proxy: {
      '/api': {
        target: process.env.VITE_API_PROXY_TARGET ?? 'http://localhost:8000',
        changeOrigin: true,
      },
    },
  },
  build: {
    outDir: 'dist',
    sourcemap: false,
    rollupOptions: {
      output: {
        manualChunks: chunkFor,
      },
    },
  },
})
