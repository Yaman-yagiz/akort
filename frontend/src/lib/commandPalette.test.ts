import { afterEach, describe, expect, it, vi } from 'vitest'
import { commandModifierLabel } from './commandPalette'

function useAgent(userAgent: string, platform?: string) {
  vi.spyOn(window.navigator, 'userAgent', 'get').mockReturnValue(userAgent)
  Object.defineProperty(window.navigator, 'userAgentData', {
    value: platform === undefined ? undefined : { platform },
    configurable: true,
  })
}

afterEach(() => {
  vi.restoreAllMocks()
  Reflect.deleteProperty(window.navigator, 'userAgentData')
})

describe('commandModifierLabel', () => {
  it('Chromium: ⌘ if userAgentData is macOS', () => {
    useAgent('Mozilla/5.0 (X11; Linux x86_64)', 'macOS')
    expect(commandModifierLabel()).toBe('⌘')
  })

  it('Chromium: Ctrl if userAgentData is Windows', () => {
    useAgent('Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7)', 'Windows')
    expect(commandModifierLabel()).toBe('Ctrl')
  })

  it('without userAgentData (Safari, Firefox) looks at the user-agent string', () => {
    useAgent('Mozilla/5.0 (iPhone; CPU iPhone OS 17_0 like Mac OS X)')
    expect(commandModifierLabel()).toBe('⌘')
    useAgent('Mozilla/5.0 (X11; Linux x86_64; rv:130.0) Gecko/20100101 Firefox/130.0')
    expect(commandModifierLabel()).toBe('Ctrl')
  })
})
