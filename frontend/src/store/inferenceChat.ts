import { create } from 'zustand'
import { createJSONStorage, persist, type StateStorage } from 'zustand/middleware'
import type { ChatResult } from '@/lib/inference'

/**
 * Cikarim oturumu sohbetleri: oturum ve kullanici basina, YALNIZCA bu
 * tarayici sekmesinde (sessionStorage).
 *
 * Sunucu konusma tutmaz (vekil durumsuzdur, motor her istegi bagimsiz
 * isler). Eskiden gecmis bilesenin icindeydi: sekme degisince, listeden
 * oturuma donunce ya da sayfa yenilenince kayboluyordu. Burada sekme
 * kapanana, "Temizle"ye basilana, cikis yapilana ya da oturum silinene kadar
 * kalir. Anahtar kullaniciyi icerir: ayni sekmede baska biri giris yaparsa
 * onceki kisinin sohbetini gormez. Konusma OZETLENMEZ; baglam dolarsa motor
 * hata verir ve arayuz bunu soyler.
 */

export interface ChatTurn {
  role: 'user' | 'assistant'
  content: string
  reasoning?: string
  stats?: ChatResult
  cancelled?: boolean
  /** Yaniti ureten istekteki sistem istemi (degisti mi, gosterilebilsin). */
  system?: string
  /** Belgelerle sohbet: cevabin dayandigi parcalar. */
  sources?: Array<{ ordinal: number; context: string | null; text: string; score: number }>
  /** Cevabin parcalara dayanmasi (POST /rag/grounding); denetlenemediyse yok. */
  grounding?: { support: number | null; unsupported_numbers: string[] }
}

/** Belgelerle sohbet ayarlari (oturum ve kullanici basina). */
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
  // Hukuk korpusu (1.392 soru): yeniden siralamasiz en iyisi vektor (hit@5
  // 0,914; hibrit 0,898). En iyi kurgu hibrit + yeniden siralama, 30 aday
  // (0,968); ikinci bir oturum istedigi icin varsayilan kapali.
  mode: 'vector',
  topK: 5,
  rerank: false,
  rerankTopN: 30,
}

export interface SessionChat {
  system: string
  draft: string
  turns: ChatTurn[]
  /** null: oturumun baglamina gore varsayilan. */
  maxTokens: number | null
  temperature: number
  /** Eski sekme kayitlarinda yok: 1 (kisit yok) sayilir. */
  topP?: number
  /** Belgelerle sohbet; bos indeks = kapali. */
  rag?: ChatRagSettings
  updatedAt: number
}

/** Sekme deposu sinirli (~5 MB): cok uzun sohbetin en eski turlari duser. */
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

// Gizli pencere, kota ya da engellenmis depo: sohbet yine calisir, yalnizca
// sekme yenilenince kalmaz.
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
      // Kota doldu ya da depo kapali: bellekteki durum gecerli kalir.
    }
  },
  removeItem(name) {
    try {
      sessionStorage.removeItem(name)
    } catch {
      // Depo kapali.
    }
  },
}

interface InferenceChatState {
  chats: Record<string, SessionChat>
  update: (key: string, patch: Partial<Omit<SessionChat, 'updatedAt'>>) => void
  /** Bir oturumun butun kullanicilardaki sohbeti (oturum silindi). */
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
