import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { signInAsResearcher } from '@/components/domain/lifecycle.testing'
import { useAuthStore } from './auth'
import { MAX_STORED_TURNS, chatKey, useInferenceChatStore } from './inferenceChat'

describe('cikarim sohbet deposu', () => {
  beforeEach(() => {
    useInferenceChatStore.setState({ chats: {} })
    sessionStorage.clear()
  })
  afterEach(() => vi.unstubAllGlobals())

  it('yalnizca bu sekmede (sessionStorage) tutulur, localStorage kullanilmaz', () => {
    useInferenceChatStore.getState().update(chatKey('u1', 's1'), {
      turns: [{ role: 'user', content: 'merhaba' }],
    })
    expect(sessionStorage.getItem('akort.inference-chat')).toContain('merhaba')
    expect(localStorage.getItem('akort.inference-chat')).toBeNull()
  })

  it('cok uzun sohbetin en eski turlari duser', () => {
    const turns = Array.from({ length: MAX_STORED_TURNS + 5 }, (_, index) => ({
      role: 'user' as const,
      content: `mesaj ${index}`,
    }))
    useInferenceChatStore.getState().update(chatKey('u1', 's1'), { turns })
    const kept = useInferenceChatStore.getState().chats[chatKey('u1', 's1')].turns
    expect(kept).toHaveLength(MAX_STORED_TURNS)
    expect(kept[0].content).toBe('mesaj 5')
  })

  it('silinen oturumun sohbeti butun kullanicilarda gider, digerleri kalir', () => {
    const { update, forgetSession } = useInferenceChatStore.getState()
    update(chatKey('u1', 's1'), { draft: 'a' })
    update(chatKey('u2', 's1'), { draft: 'b' })
    update(chatKey('u1', 's2'), { draft: 'c' })
    forgetSession('s1')
    expect(Object.keys(useInferenceChatStore.getState().chats)).toEqual([chatKey('u1', 's2')])
  })

  it('cikis yapinca sekmedeki sohbetler silinir', async () => {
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
