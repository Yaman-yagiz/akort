import { create } from 'zustand'
import { createJSONStorage, persist, type StateStorage } from 'zustand/middleware'
import type { ChatResult } from '@/lib/inference'

/**
 * Inference session chats: per session and user, ONLY in this browser
 * tab (sessionStorage).
 *
 * The server keeps no conversation (the proxy is stateless, the engine handles
 * each request independently). The history used to live inside the component:
 * it was lost on a tab change, on returning to the session from the list or on
 * page reload. Here it stays until the tab closes, "Temizle" is pressed, the
 * user signs out or the session is deleted. The key includes the user: if someone
 * else signs in in the same tab, they do not see the previous person's chat. The
 * conversation is NOT SUMMARIZED; if the context fills up the engine returns an
 * error and the UI says so.
 */

export interface ChatTurn {
  role: 'user' | 'assistant'
  content: string
  reasoning?: string
  stats?: ChatResult
  cancelled?: boolean
  /** The system prompt of the request that produced the answer (so a change can be shown). */
  system?: string
  /** Chat with documents: the chunks the answer relies on. */
  sources?: Array<{ ordinal: number; context: string | null; text: string; score: number }>
  /** Grounding of the answer in the chunks (POST /rag/grounding); absent if not checked. */
  grounding?: { support: number | null; unsupported_numbers: string[] }
}

/** Chat-with-documents settings (per session and user). */
export interface ChatRagSettings {
  corpusId: string
  indexId: string
  mode: 'vector' | 'keyword' | 'hybrid'
  topK: number
  rerank: boolean
  rerankTopN: number
}

export const DEFAULT_RAG: ChatRagSettings = {
  corpusId: '',
  indexId: '',
  // Law corpus (1,392 questions): without reranking the best is vector (hit@5
  // 0.914; hybrid 0.898). The best setup is hybrid + reranking, 30 candidates
  // (0.968); it is off by default because it needs a second session.
  mode: 'vector',
  topK: 5,
  rerank: false,
  rerankTopN: 30,
}

export interface SessionChat {
  system: string
  draft: string
  turns: ChatTurn[]
  /** null: default based on the session's context. */
  maxTokens: number | null
  temperature: number
  /** Missing in old tab records: counted as 1 (no limit). */
  topP?: number
  /** Chat with documents; empty index = off. */
  rag?: ChatRagSettings
  updatedAt: number
}

/** Tab storage is limited (~5 MB): the oldest turns of a very long chat drop. */
export const MAX_STORED_TURNS = 200
const MAX_STORED_CHATS = 20

export const EMPTY_CHAT: SessionChat = Object.freeze({
  system: '',
  draft: '',
  turns: [],
  maxTokens: null,
  temperature: 0.7,
  topP: 1,
  updatedAt: 0,
}) as SessionChat

export const chatKey = (userId: string, sessionId: string): string => `${userId}:${sessionId}`

// Private window, quota or blocked storage: the chat still works, it just
// does not survive a tab reload.
const tabStorage: StateStorage = {
  getItem(name) {
    try {
      return sessionStorage.getItem(name)
    } catch {
      return null
    }
  },
  setItem(name, value) {
    try {
      sessionStorage.setItem(name, value)
    } catch {
      // Quota full or storage off: the in-memory state stays valid.
    }
  },
  removeItem(name) {
    try {
      sessionStorage.removeItem(name)
    } catch {
      // Storage off.
    }
  },
}

interface InferenceChatState {
  chats: Record<string, SessionChat>
  update: (key: string, patch: Partial<Omit<SessionChat, 'updatedAt'>>) => void
  /** A session's chats across all users (the session was deleted). */
  forgetSession: (sessionId: string) => void
  clearAll: () => void
}

export const useInferenceChatStore = create<InferenceChatState>()(
  persist(
    (set, get) => ({
      chats: {},
      update(key, patch) {
        const current = get().chats[key] ?? EMPTY_CHAT
        const next: SessionChat = { ...current, ...patch, updatedAt: Date.now() }
        if (next.turns.length > MAX_STORED_TURNS) next.turns = next.turns.slice(-MAX_STORED_TURNS)
        const chats = { ...get().chats, [key]: next }
        const keys = Object.keys(chats)
        if (keys.length > MAX_STORED_CHATS) {
          keys
            .sort((a, b) => chats[a].updatedAt - chats[b].updatedAt)
            .slice(0, keys.length - MAX_STORED_CHATS)
            .forEach((old) => delete chats[old])
        }
        set({ chats })
      },
      forgetSession(sessionId) {
        set({
          chats: Object.fromEntries(
            Object.entries(get().chats).filter(([key]) => !key.endsWith(`:${sessionId}`)),
          ),
        })
      },
      clearAll() {
        set({ chats: {} })
      },
    }),
    {
      name: 'akort.inference-chat',
      storage: createJSONStorage(() => tabStorage),
      version: 1,
      partialize: (state) => ({ chats: state.chats }),
    },
  ),
)
