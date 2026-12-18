import { describe, expect, it } from 'vitest'
import { terminalLine } from './logText'

describe('terminalLine', () => {
  it('keeps only the last update of a progress bar', () => {
    expect(terminalLine('  4%|4  | 9/225\r  5%|5  | 12/225\r100%|##| 225/225')).toBe(
      '100%|##| 225/225',
    )
  })

  it('skips a trailing empty `\\r` piece', () => {
    expect(terminalLine('adim 1\radim 2\r')).toBe('adim 2')
  })

  it('leaves a line without `\\r` alone', () => {
    expect(terminalLine("{'loss': 0.5}")).toBe("{'loss': 0.5}")
  })

  it('drops cursor and color escape sequences', () => {
    expect(terminalLine("\x1b[A{'eval_loss': 0.0163}")).toBe("{'eval_loss': 0.0163}")
    expect(terminalLine('\x1b[31mERROR\x1b[0m CUDA')).toBe('ERROR CUDA')
  })
})
