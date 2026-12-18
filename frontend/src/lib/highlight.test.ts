import { describe, expect, it } from 'vitest'
import { matchesSearch, searchPattern, splitMatches } from './highlight'

describe('log search and highlight', () => {
  it('splits matches case-insensitively', () => {
    const pattern = searchPattern('oom')
    expect(splitMatches('CUDA OOM: out of memory (oom)', pattern)).toEqual([
      { text: 'CUDA ', match: false },
      { text: 'OOM', match: true },
      { text: ': out of memory (', match: false },
      { text: 'oom', match: true },
      { text: ')', match: false },
    ])
  })

  it('special characters are searched as plain text', () => {
    const pattern = searchPattern('eval/loss (')
    expect(matchesSearch("{'eval/loss (step)': 1.2}", pattern)).toBe(true)
    expect(splitMatches('a.b', searchPattern('.'))).toEqual([
      { text: 'a', match: false },
      { text: '.', match: true },
      { text: 'b', match: false },
    ])
  })

  it('an empty search lets everything through and marks nothing', () => {
    expect(searchPattern('   ')).toBeNull()
    expect(matchesSearch('herhangi', null)).toBe(true)
    expect(splitMatches('herhangi', null)).toEqual([{ text: 'herhangi', match: false }])
  })

  it('the same pattern carries no state across consecutive calls', () => {
    const pattern = searchPattern('x')
    expect(matchesSearch('x', pattern)).toBe(true)
    expect(matchesSearch('x', pattern)).toBe(true)
  })
})
