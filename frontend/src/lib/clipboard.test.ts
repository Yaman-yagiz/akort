import { afterEach, describe, expect, it, vi } from 'vitest'
import { copyText } from './clipboard'

function setClipboard(value: unknown) {
  Object.defineProperty(navigator, 'clipboard', { value, configurable: true })
}

function setExecCommand(impl: (command: string) => boolean) {
  const spy = vi.fn(impl)
  Object.defineProperty(document, 'execCommand', { value: spy, configurable: true })
  return spy
}

describe('copyText', () => {
  afterEach(() => {
    setClipboard(undefined)
    vi.restoreAllMocks()
  })

  it('guvenli baglamda Clipboard API kullanilir', async () => {
    const writeText = vi.fn(async () => undefined)
    setClipboard({ writeText })
    const exec = setExecCommand(() => true)
    expect(await copyText('merhaba')).toBe(true)
    expect(writeText).toHaveBeenCalledWith('merhaba')
    expect(exec).not.toHaveBeenCalled()
  })

  it('HTTP uzerinden (Clipboard API yok) gizli alanla kopyalar ve alani kaldirir', async () => {
    setClipboard(undefined)
    let copied = ''
    const exec = setExecCommand((command) => {
      const area = document.activeElement as HTMLTextAreaElement
      copied = area.value.slice(area.selectionStart, area.selectionEnd)
      return command === 'copy'
    })
    expect(await copyText('curl -o model.gguf …')).toBe(true)
    expect(exec).toHaveBeenCalledWith('copy')
    expect(copied).toBe('curl -o model.gguf …')
    expect(document.querySelector('textarea')).toBeNull()
  })

  it('Clipboard API reddederse eski yola duser', async () => {
    setClipboard({ writeText: vi.fn(async () => Promise.reject(new Error('izin yok'))) })
    setExecCommand(() => true)
    expect(await copyText('x')).toBe(true)
  })

  it('iki yol da basarisizsa false doner (kullaniciya "kopyalandi" denmez)', async () => {
    setClipboard(undefined)
    setExecCommand(() => false)
    expect(await copyText('x')).toBe(false)
  })

  it('acik bir diyalogda alan diyalogun icine eklenir ve odak geri verilir', async () => {
    setClipboard(undefined)
    const dialog = document.createElement('div')
    dialog.setAttribute('role', 'dialog')
    const button = document.createElement('button')
    dialog.appendChild(button)
    document.body.appendChild(dialog)
    button.focus()
    let parent: Element | null = null
    setExecCommand(() => {
      parent = document.activeElement?.parentElement ?? null
      return true
    })
    expect(await copyText('gizli')).toBe(true)
    expect(parent).toBe(dialog)
    expect(document.activeElement).toBe(button)
    dialog.remove()
  })
})
