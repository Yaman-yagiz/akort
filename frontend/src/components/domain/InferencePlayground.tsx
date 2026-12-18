import { Eraser, Hourglass, Info, Send, Square } from 'lucide-react'
import { useEffect, useRef, useState } from 'react'
import { useTranslation } from 'react-i18next'
import { Link } from 'react-router-dom'
import {
  Alert,
  Button,
  Field,
  NumberField,
  Panel,
  PanelBody,
  PanelHeader,
  Textarea,
} from '@/components/ui'
import { ChatRagSettingsPanel } from '@/components/domain/ChatRagSettings'
import {
  useBaseModels,
  useCreateInferenceSession,
  useRagGrounding,
  useRagSearch,
} from '@/hooks/queries'
import { ApiError } from '@/lib/api'
import { formatDecimal, formatNumber, formatPercent } from '@/lib/format'
import {
  contextUsed,
  decodeRate,
  streamChat,
  type ChatMessage,
  type ChatResult,
} from '@/lib/inference'
import { cn } from '@/lib/utils'
import type { InferenceSession, RagSearchResult } from '@/lib/types'
import { useAuthStore } from '@/store/auth'
import { EMPTY_CHAT, chatKey, useInferenceChatStore, type ChatTurn } from '@/store/inferenceChat'

/** Context use above this ratio is shown with a warning. */
const CONTEXT_WARN_RATIO = 0.85

/**
 * Chat screen: streaming conversation with a session.
 *
 * Requests go through the Akort API proxy (the engine's port is not exposed).
 * The whole conversation is sent with every message; the server keeps no
 * conversation. History is stored in this browser tab, per session and user
 * (`store/inferenceChat`): it is not lost when switching tabs, returning to the
 * session or reloading the page. The conversation is not summarized; if the
 * context fills up, the engine returns an error. The measured time to first
 * token, the number of generated tokens and the stream speed are written under
 * the answer (numbers from the engine's `usage` field, not estimates).
 */
export function InferencePlayground({ session }: { session: InferenceSession }) {
  const { t } = useTranslation()
  // Chat requires `inference:use`; without it the user sees the session but cannot write.
  const canUse = useAuthStore((state) => state.can('inference:use', session.project_id))
  const ready = session.status === 'ready' && canUse
  const maxLen = session.config_json?.max_model_len ?? 4096
  const userId = useAuthStore((state) => state.user?.id ?? 'anon')
  const key = chatKey(userId, session.id)
  const chat = useInferenceChatStore((state) => state.chats[key]) ?? EMPTY_CHAT
  const update = useInferenceChatStore((state) => state.update)
  const { system, draft, turns, temperature } = chat
  const topP = chat.topP ?? 1
  // If the prompt changed in the middle of a conversation: earlier answers stay in the
  // history and are sent again with every request; small models keep that pattern. Users
  // said "I changed it but nothing changed" (2026-10-04).
  const lastAnswer = [...turns].reverse().find((turn) => turn.role === 'assistant')
  const systemChanged = lastAnswer?.system !== undefined && lastAnswer.system !== system.trim()
  const maxTokens = chat.maxTokens ?? Math.min(512, maxLen)
  // Chat with documents (ADR-0016): if an index is selected, every message runs a search.
  const rag = chat.rag
  const search = useRagSearch()
  const groundingCheck = useRagGrounding()
  const prepare = useCreateInferenceSession()
  const baseModels = useBaseModels({ modality: 'text', limit: 100 })
  // If there is no embedding or reranking session: the reason and one-click setup.
  const [ragNeed, setRagNeed] = useState<{
    kind: 'embed' | 'rerank'
    detail: Record<string, unknown>
  } | null>(null)
  // The streaming answer lives only in the component: it is not written to the tab
  // store on every chunk; it is added to the history when it ends (or is stopped).
  const [live, setLive] = useState<ChatTurn | null>(null)
  const liveRef = useRef<ChatTurn | null>(null)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<{ message: string; hint: boolean } | null>(null)
  const [notice, setNotice] = useState<string | null>(null)
  const abortRef = useRef<AbortController | null>(null)
  const endRef = useRef<HTMLDivElement>(null)

  // Leaving the page stops an unfinished stream; the answer so far is written to the
  // history as "stopped".
  useEffect(() => () => abortRef.current?.abort(), [])
  useEffect(() => {
    endRef.current?.scrollIntoView?.({ block: 'nearest' })
  }, [turns, live])

  const turnsNow = () => useInferenceChatStore.getState().chats[key]?.turns ?? []
  const showLive = (turn: ChatTurn | null) => {
    liveRef.current = turn
    setLive(turn)
  }

  async function prepareMissing() {
    if (!ragNeed) return
    const detail = ragNeed.detail
    let source: Record<string, unknown> | null = null
    if (ragNeed.kind === 'embed') {
      if (detail.model_version_id) source = { model_version_id: detail.model_version_id }
      else if (detail.base_model_id) source = { base_model_id: detail.base_model_id }
    } else {
      const rerankers = (baseModels.data?.items ?? []).filter((model) =>
        model.task_types.includes('reranking'),
      )
      const chosen =
        rerankers.find((model) => model.hf_id === 'BAAI/bge-reranker-v2-m3') ?? rerankers[0]
      if (chosen) source = { base_model_id: chosen.id }
    }
    if (!source) {
      setError({ message: t('inference.rag.cannotPrepare'), hint: false })
      return
    }
    try {
      await prepare.mutateAsync({
        project_id: session.project_id,
        name:
          ragNeed.kind === 'embed' ? t('inference.rag.embedName') : t('inference.rag.rerankName'),
        ...source,
      })
      setRagNeed(null)
      setNotice(t('inference.rag.preparing'))
    } catch (exception) {
      setError({
        message: exception instanceof ApiError ? exception.message : t('errors.unknown'),
        hint: false,
      })
    }
  }

  async function send() {
    const content = draft.trim()
    if (!content || busy) return
    setError(null)
    setNotice(null)
    setRagNeed(null)
    // Chat with documents: the relevant chunks are retrieved first. The request goes
    // with the prompt used in end-to-end evaluation (built by the server); the screen
    // shows only the plain question.
    let found: RagSearchResult | null = null
    if (rag?.indexId) {
      setBusy(true)
      try {
        found = await search.mutateAsync({
          indexId: rag.indexId,
          query: content,
          top_k: rag.topK,
          retrieval_mode: rag.mode,
          rerank: rag.rerank,
          rerank_top_n: rag.rerankTopN,
        })
      } catch (exception) {
        setBusy(false)
        // Missing session: the reason and the setup button in the same box; no separate error.
        if (exception instanceof ApiError && exception.code === 'rag_embedding_session_required') {
          setRagNeed({ kind: 'embed', detail: exception.detail })
          return
        }
        if (exception instanceof ApiError && exception.code === 'rag_rerank_session_required') {
          setRagNeed({ kind: 'rerank', detail: exception.detail })
          return
        }
        setError({
          message: exception instanceof ApiError ? exception.message : t('errors.unknown'),
          hint: false,
        })
        return
      }
    }
    const history: ChatTurn[] = [...turns, { role: 'user', content }]
    update(key, { turns: history, draft: '' })
    showLive({ role: 'assistant', content: '' })
    const systemText = system.trim() || found?.prompt.system || ''
    const messages: ChatMessage[] = [
      ...(systemText ? [{ role: 'system' as const, content: systemText }] : []),
      ...turns.map(({ role, content: text }) => ({ role, content: text })),
      { role: 'user', content: found ? found.prompt.user : content },
    ]
    const controller = new AbortController()
    abortRef.current = controller
    setBusy(true)
    try {
      const result: ChatResult = await streamChat(
        session.id,
        messages,
        { max_tokens: maxTokens, temperature, top_p: topP },
        {
          signal: controller.signal,
          onDelta: (text, reasoning) => showLive({ role: 'assistant', content: text, reasoning }),
        },
      )
      // Chat with documents: is the answer grounded in the chunks (same rule as the
      // end-to-end measurement). If the check fails the answer is still shown; only the
      // indicator is missing.
      let grounding: ChatTurn['grounding']
      if (found && found.hits.length > 0 && result.text.trim()) {
        try {
          const check = await groundingCheck.mutateAsync({
            answer: result.text,
            contexts: found.hits.map((hit) => hit.text),
          })
          grounding = { support: check.support, unsupported_numbers: check.unsupported_numbers }
        } catch {
          grounding = undefined
        }
      }
      update(key, {
        turns: [
          ...turnsNow(),
          {
            role: 'assistant',
            content: result.text,
            reasoning: result.reasoning,
            stats: result,
            system: system.trim(),
            sources: found?.hits.map((hit) => ({
              ordinal: hit.ordinal,
              context: hit.context,
              text: hit.text,
              score: hit.score,
            })),
            grounding,
          },
        ],
      })
    } catch (exception) {
      if (controller.signal.aborted) {
        const partial = liveRef.current
        update(key, {
          turns: [
            ...turnsNow(),
            {
              role: 'assistant',
              content: partial?.content ?? '',
              reasoning: partial?.reasoning,
              cancelled: true,
            },
          ],
        })
      } else {
        // A rejected message leaves the history and goes back to the input box.
        // If it stayed in the history it would be resent with every later request, and
        // a message exceeding the context would silently lock the whole conversation.
        const current = useInferenceChatStore.getState().chats[key]
        const kept = turnsNow()
        update(key, {
          turns: kept[kept.length - 1]?.role === 'user' ? kept.slice(0, -1) : kept,
          draft: current?.draft ? current.draft : content,
        })
        setError({
          message: exception instanceof ApiError ? exception.message : t('errors.unknown'),
          // The engine's 400 is almost always context or max_tokens: the message also
          // says what to do.
          hint:
            exception instanceof ApiError &&
            exception.code === 'engine_error' &&
            exception.status === 400,
        })
      }
    } finally {
      abortRef.current = null
      showLive(null)
      setBusy(false)
    }
  }

  const shown: ChatTurn[] = live ? [...turns, live] : turns
  const lastStats = [...turns].reverse().find((turn) => turn.stats)?.stats
  const used = contextUsed(lastStats)
  const nearFull = used !== null && used >= maxLen * CONTEXT_WARN_RATIO

  return (
    <div className="grid gap-4 lg:grid-cols-[1fr_18rem]">
      <Panel className="flex min-h-112 flex-col">
        <PanelHeader
          title={t('inference.playground.title')}
          description={t('inference.playground.hint')}
          actions={
            <Button
              size="sm"
              variant="ghost"
              onClick={() => {
                update(key, { turns: [] })
                setError(null)
              }}
              disabled={busy || turns.length === 0}
            >
              <Eraser className="h-3.5 w-3.5" aria-hidden />
              {t('inference.playground.clear')}
            </Button>
          }
        />
        <div className="flex-1 space-y-3 overflow-y-auto p-4" aria-live="polite">
          {shown.length === 0 && (
            <p className="text-xs text-ink-faint">
              {ready
                ? t('inference.playground.empty')
                : session.status === 'ready'
                  ? t('errors.permission_denied', { permission: t('permissions.inference.use') })
                  : t('inference.detail.notReady')}
            </p>
          )}
          {shown.map((turn, index) => (
            <TurnBubble key={index} turn={turn} streaming={busy && index === shown.length - 1} />
          ))}
          <div ref={endRef} />
        </div>
        <div className="space-y-2 border-t border-line p-3">
          {ragNeed && (
            <Alert tone="warn">
              <p>
                {ragNeed.kind === 'embed'
                  ? t('inference.rag.needEmbed', {
                      model: String(ragNeed.detail.index_model ?? ''),
                    })
                  : t('inference.rag.needRerank')}
              </p>
              <Button
                size="sm"
                variant="secondary"
                className="mt-2"
                loading={prepare.isPending}
                onClick={() => void prepareMissing()}
              >
                <Hourglass className="h-3.5 w-3.5" aria-hidden />
                {ragNeed.kind === 'embed'
                  ? t('inference.rag.prepareEmbed')
                  : t('inference.rag.prepareRerank')}
              </Button>
            </Alert>
          )}
          {notice && <Alert tone="info">{notice}</Alert>}
          {systemChanged && <Alert tone="info">{t('inference.playground.systemChanged')}</Alert>}
          {error && (
            <Alert tone="danger">
              <span className="block">{error.message}</span>
              {error.hint && (
                <span className="mt-1 block text-2xs">
                  {t('inference.playground.overflowHint')}
                </span>
              )}
            </Alert>
          )}
          <Textarea
            rows={3}
            value={draft}
            disabled={!ready}
            placeholder={t('inference.playground.placeholder')}
            aria-label={t('inference.playground.message')}
            className="font-sans text-sm"
            onChange={(event) => update(key, { draft: event.target.value })}
            onKeyDown={(event) => {
              if (event.key === 'Enter' && (event.metaKey || event.ctrlKey)) {
                event.preventDefault()
                void send()
              }
            }}
          />
          <div className="flex items-center justify-between gap-2">
            <span className="flex flex-wrap items-center gap-x-3 text-2xs text-ink-faint">
              <span>{t('inference.playground.sendHint')}</span>
              {used !== null && (
                <span
                  data-testid="context-used"
                  className={cn('font-mono', nearFull && 'text-warn')}
                >
                  {t('inference.playground.context', {
                    used: formatNumber(used),
                    max: formatNumber(maxLen),
                  })}
                </span>
              )}
              {nearFull && (
                <span className="text-warn">{t('inference.playground.contextNearFull')}</span>
              )}
            </span>
            {busy ? (
              <Button size="sm" variant="secondary" onClick={() => abortRef.current?.abort()}>
                <Square className="h-3.5 w-3.5" aria-hidden />
                {t('inference.playground.stop')}
              </Button>
            ) : (
              <Button
                size="sm"
                variant="primary"
                disabled={!ready || !draft.trim()}
                onClick={() => void send()}
              >
                <Send className="h-3.5 w-3.5" aria-hidden />
                {t('inference.playground.send')}
              </Button>
            )}
          </div>
        </div>
      </Panel>

      <Panel>
        <PanelHeader
          title={t('inference.playground.settings')}
          description={t('inference.playground.settingsHint')}
        />
        <PanelBody className="space-y-3">
          <ChatRagSettingsPanel
            projectId={session.project_id}
            value={rag}
            onChange={(next) => update(key, { rag: next })}
          />
          <Field
            label={t('inference.playground.system')}
            hint={t('inference.playground.systemHint')}
          >
            <Textarea
              rows={4}
              value={system}
              className="font-sans text-xs"
              placeholder={t('inference.playground.systemPlaceholder')}
              onChange={(event) => update(key, { system: event.target.value })}
            />
          </Field>
          <Field
            label={t('inference.playground.maxTokens')}
            hint={t('inference.playground.maxTokensHint', { max: formatNumber(maxLen) })}
          >
            <NumberField
              value={maxTokens}
              onValueChange={(value) => update(key, { maxTokens: value })}
              min={1}
              max={maxLen}
              step={64}
              aria-label={t('inference.playground.maxTokens')}
            />
          </Field>
          <Field
            label={t('inference.playground.temperature')}
            hint={t('inference.playground.temperatureHint')}
          >
            <NumberField
              value={temperature}
              onValueChange={(value) => update(key, { temperature: value })}
              min={0}
              max={2}
              step={0.1}
              aria-label={t('inference.playground.temperature')}
            />
          </Field>
          <Field label={t('inference.playground.topP')} hint={t('inference.playground.topPHint')}>
            <NumberField
              value={topP}
              onValueChange={(value) => update(key, { topP: value })}
              min={0.05}
              max={1}
              step={0.05}
              aria-label={t('inference.playground.topP')}
            />
          </Field>
          <SettingsHelp maxLen={maxLen} />
        </PanelBody>
      </Panel>
    </div>
  )
}

/** Short explanation of the settings and chat concepts; details in the Guide. */
function SettingsHelp({ maxLen }: { maxLen: number }) {
  const { t } = useTranslation()
  const items = [
    t('inference.playground.help.token'),
    t('inference.playground.help.context', { max: formatNumber(maxLen) }),
    t('inference.playground.help.memory'),
    t('inference.playground.help.sampling'),
    t('inference.playground.help.stats'),
  ]
  return (
    <details className="group rounded-panel border border-info/30 bg-info/6 px-3 py-2 text-2xs leading-relaxed text-ink-muted">
      <summary className="flex cursor-pointer items-center gap-1.5 font-medium text-info">
        <Info className="h-3.5 w-3.5" aria-hidden />
        {t('inference.playground.help.title')}
      </summary>
      <ul className="mt-2 space-y-1.5">
        {items.map((item) => (
          <li key={item}>{item}</li>
        ))}
      </ul>
      <Link to="/app/docs/cikarim" className="mt-2 inline-block text-signal hover:underline">
        {t('docs.readMore')}
      </Link>
    </details>
  )
}

function TurnBubble({ turn, streaming }: { turn: ChatTurn; streaming: boolean }) {
  const { t } = useTranslation()
  const user = turn.role === 'user'
  const stats = turn.stats
  const rate = stats ? decodeRate(stats) : null
  return (
    <div className={cn('flex', user ? 'justify-end' : 'justify-start')}>
      <div
        className={cn(
          'max-w-[85%] space-y-1 rounded-panel border px-3 py-2',
          user ? 'border-signal/30 bg-signal/8' : 'border-line bg-surface-sunken',
        )}
      >
        <p className="label-caps">
          {user ? t('inference.playground.you') : t('inference.playground.assistant')}
        </p>
        {turn.reasoning && (
          <details className="text-2xs text-ink-faint">
            <summary className="cursor-pointer">{t('inference.playground.reasoning')}</summary>
            <p className="mt-1 whitespace-pre-wrap">{turn.reasoning}</p>
          </details>
        )}
        <p className="whitespace-pre-wrap wrap-break-word text-sm text-ink">
          {turn.content || (streaming ? '…' : '')}
        </p>
        {turn.grounding && (
          <p className="text-2xs" data-testid="turn-grounding">
            {turn.grounding.support !== null && (
              <span className="font-mono text-ink-faint">
                {t('inference.rag.support', { value: formatPercent(turn.grounding.support) })}
              </span>
            )}
            {turn.grounding.unsupported_numbers.length > 0 && (
              <span className="ml-2 font-medium text-warn">
                {t('inference.rag.unsupportedNumbers', {
                  numbers: turn.grounding.unsupported_numbers.join(', '),
                })}
              </span>
            )}
          </p>
        )}
        {turn.sources && turn.sources.length > 0 && (
          <details className="text-2xs text-ink-muted" data-testid="turn-sources">
            <summary className="cursor-pointer font-medium text-signal">
              {t('inference.rag.sources', { count: turn.sources.length })}
            </summary>
            <ol className="mt-1 space-y-1">
              {turn.sources.map((source, index) => (
                <li key={source.ordinal}>
                  <span className="font-medium text-ink">
                    [{index + 1}] {source.context ?? `#${source.ordinal}`}
                  </span>{' '}
                  <span className="font-mono text-ink-faint">{source.score.toFixed(3)}</span>
                  <p className="line-clamp-3">{source.text}</p>
                </li>
              ))}
            </ol>
          </details>
        )}
        {turn.cancelled && (
          <p className="text-2xs text-warn">{t('inference.playground.cancelled')}</p>
        )}
        {stats && (
          <p className="font-mono text-2xs text-ink-faint" data-testid="turn-stats">
            {t('inference.playground.stats', {
              ttft: stats.ttftMs === null ? '—' : formatNumber(Math.round(stats.ttftMs)),
              tokens: formatNumber(stats.usage?.completion_tokens ?? null),
              rate: formatDecimal(rate, 1),
            })}
          </p>
        )}
      </div>
    </div>
  )
}
