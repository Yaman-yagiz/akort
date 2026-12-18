import { readFileSync } from 'node:fs'
import path from 'node:path'
import react from '@vitejs/plugin-react'
import { defineConfig } from 'vitest/config'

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
  test: {
    globals: true,
    environment: 'jsdom',
    setupFiles: ['./src/test/setup.ts'],
    css: false,
    include: ['src/**/*.test.{ts,tsx}'],
    // In CI the tests run with coverage and on a slower machine; with the default 5 s
    // limit heavy page tests failed now and then (DocsPage search, 5.3 s).
    testTimeout: 15_000,
    // `npm run test:coverage` (make test-frontend, CI) fails below these thresholds.
    coverage: {
      provider: 'v8',
      include: ['src/**/*.{ts,tsx}'],
      exclude: ['src/**/*.test.{ts,tsx}', 'src/test/**', 'src/main.tsx', 'src/vite-env.d.ts'],
      reporter: ['text-summary'],
      // Measured 2026-10-21: statements 80.09 · branches 73.64 · functions 73.89 ·
      // lines 81.08 (896 tests). Each threshold is the integer part of the measured
      // value; it is only ever raised.
      thresholds: { statements: 80, branches: 73, functions: 73, lines: 81 },
    },
  },
})
