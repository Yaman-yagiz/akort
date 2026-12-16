import '@testing-library/jest-dom/vitest'
import { cleanup } from '@testing-library/react'
import { afterEach, vi } from 'vitest'
import { loadLanguage } from '@/i18n'

// Uygulamada Turkce sozluk ayri parcadir; testler dili dogrudan degistirdigi
// icin kurulumda onceden yuklenir.
await loadLanguage('tr')

afterEach(() => {
  cleanup()
})

// jsdom bu API'leri saglamaz.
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
