import '@testing-library/jest-dom/vitest'
import { cleanup } from '@testing-library/react'
import { afterEach, vi } from 'vitest'
import { loadLanguage } from '@/i18n'

// In the app the Turkish dictionary is a separate chunk; tests switch the language
// directly, so it is preloaded in setup.
await loadLanguage('tr')

afterEach(() => {
  cleanup()
})

// jsdom does not provide these APIs.
class ResizeObserverStub {
  observe(): void {}
  unobserve(): void {}
  disconnect(): void {}
}
vi.stubGlobal('ResizeObserver', ResizeObserverStub)
vi.stubGlobal(
  'matchMedia',
  vi.fn().mockImplementation((query: string) => ({
    matches: false,
    media: query,
    onchange: null,
    addListener: vi.fn(),
    removeListener: vi.fn(),
    addEventListener: vi.fn(),
    removeEventListener: vi.fn(),
    dispatchEvent: vi.fn(),
  })),
)
vi.stubGlobal(
  'EventSource',
  class {
    close(): void {}
    addEventListener(): void {}
    onopen: (() => void) | null = null
    onerror: (() => void) | null = null
  },
)
