import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { signInAsResearcher } from '@/components/domain/lifecycle.testing'
import { useAuthStore } from './auth'
import { MAX_STORED_TURNS, chatKey, useInferenceChatStore } from './inferenceChat'

describe('inference chat store', () => {
  beforeEach(() => {
    useInferenceChatStore.setState({ chats: {} })
    sessionStorage.clear()
  })
  afterEach(() => vi.unstubAllGlobals())

  it('kept only in this tab (sessionStorage), localStorage is not used', () => {
    useInferenceChatStore.getState().update(chatKey('u1', 's1'), {
      turns: [{ role: 'user', content: 'merhaba' }],
    })
    expect(sessionStorage.getItem('akort.inference-chat')).toContain('merhaba')
    expect(localStorage.getItem('akort.inference-chat')).toBeNull()
  })

  it('the oldest turns of a very long chat are dropped', () => {
    const turns = Array.from({ length: MAX_STORED_TURNS + 5 }, (_, index) => ({
      role: 'user' as const,
      content: `mesaj ${index}`,
    }))
    useInferenceChatStore.getState().update(chatKey('u1', 's1'), { turns })
    const kept = useInferenceChatStore.getState().chats[chatKey('u1', 's1')].turns
    expect(kept).toHaveLength(MAX_STORED_TURNS)
    expect(kept[0].content).toBe('mesaj 5')
  })

  it('the chat of a deleted session goes for all users, the others stay', () => {
    const { update, forgetSession } = useInferenceChatStore.getState()
    update(chatKey('u1', 's1'), { draft: 'a' })
    update(chatKey('u2', 's1'), { draft: 'b' })
    update(chatKey('u1', 's2'), { draft: 'c' })
    forgetSession('s1')
    expect(Object.keys(useInferenceChatStore.getState().chats)).toEqual([chatKey('u1', 's2')])
  })

  it('signing out deletes the chats in the tab', async () => {
    vi.stubGlobal(
      'fetch',
      vi.fn(async () => new Response(JSON.stringify({ message: 'ok' }), { status: 200 })),
    )
    signInAsResearcher()
    useInferenceChatStore.getState().update(chatKey('u1', 's1'), {
      turns: [{ role: 'user', content: 'gizli' }],
    })
    await useAuthStore.getState().logout()
    expect(useInferenceChatStore.getState().chats).toEqual({})
    expect(sessionStorage.getItem('akort.inference-chat')).not.toContain('gizli')
  })
})
