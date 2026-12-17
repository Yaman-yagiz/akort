import path from 'node:path'
import react from '@vitejs/plugin-react'
import { defineConfig } from 'vitest/config'

export default defineConfig({
  plugins: [react()],
  resolve: {
    alias: { '@': path.resolve(__dirname, './src') },
  },
  test: {
    globals: true,
    environment: 'jsdom',
    setupFiles: ['./src/test/setup.ts'],
    css: false,
    include: ['src/**/*.test.{ts,tsx}'],
    // CI'da testler kapsama olcumuyle ve daha yavas bir makinede kosar; varsayilan 5 sn
    // sinirinda agir sayfa testleri ara sira dusuyordu (DocsPage aramasi, 5,3 sn).
    testTimeout: 15_000,
    // `npm run test:coverage` (make test-frontend, CI) bu esiklerin altinda duser.
    coverage: {
      provider: 'v8',
      include: ['src/**/*.{ts,tsx}'],
      exclude: ['src/**/*.test.{ts,tsx}', 'src/test/**', 'src/main.tsx', 'src/vite-env.d.ts'],
      reporter: ['text-summary'],
      // Olculen 2026-10-21: statements 80,09 · branches 73,64 · functions 73,89 ·
      // lines 81,08 (896 test). Esik olculenin tam sayi kismi; yalnizca yukari tasinir.
      thresholds: { statements: 80, branches: 73, functions: 73, lines: 81 },
    },
  },
})
