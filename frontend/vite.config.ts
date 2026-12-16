import path from 'node:path'
import react from '@vitejs/plugin-react'
import { defineConfig } from 'vite'

/**
 * Parca (chunk) atamasi.
 *
 * Eskiden nesne bicimi kullaniliyordu (`charts: ['recharts']`). Rollup nesne
 * bicimindeki paketin TUM bagimliliklarini o parcaya ceker: `clsx` recharts
 * uzerinden `charts` parcasina dustu, giris parcasi `cn()` icin onu import
 * etti ve 417 KB'lik grafik parcasi /login dahil her sayfada indi.
 *
 * Simdi yalnizca grafik ekosistemi (recharts, d3-*, victory-vendor ve
 * yalnizca onlarin kullandigi yardimcilar) `charts`'a gider; uygulamanin da
 * kullandigi ortak kucuk bagimliliklar (clsx, @babel/runtime) acikca
 * `vendor`'a atanir. Geri kalan paketler Rollup'un varsayilan bolmesine
 * birakilir (ornegin lucide ikonlari yalnizca kullanan sayfayla iner).
 * Bkz. src/test/chunks.test.ts: giris zinciri grafik parcasini yuklememeli.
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

// Next.js yerine Vite secildi (bkz. docs/ADR/0001-vite-yerine-nextjs.md):
// SSR/SEO ihtiyaci yok, urun kapali agda calisan bir SPA.
export default defineConfig({
  plugins: [react()],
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
