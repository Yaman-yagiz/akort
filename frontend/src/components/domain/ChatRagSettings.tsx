import { Library } from 'lucide-react'
import { useTranslation } from 'react-i18next'
import { Link } from 'react-router-dom'
import { Field, NumberField, Select, Switch } from '@/components/ui'
import { useRagCorpora, useRagIndexes } from '@/hooks/queries'
import type { Uuid } from '@/lib/types'
import { DEFAULT_RAG, type ChatRagSettings } from '@/store/inferenceChat'
import { guidePath } from '@/lib/guideSections'

/**
 * Chat-with-documents settings (ADR-0016): when a RAG index is selected, the
 * relevant chunks are retrieved for every message and put into the prompt; the
 * sources are shown under the answer. Default: vector, 5 chunks (best measurement
 * without reranking).
 */
export function ChatRagSettingsPanel({
  projectId,
  value,
  onChange,
}: {
  projectId: Uuid
  value: ChatRagSettings | undefined
  onChange: (next: ChatRagSettings) => void
}) {
  const { t, i18n } = useTranslation()
  const rag = value ?? DEFAULT_RAG
  const enabled = Boolean(rag.indexId)
  const { data: corpora } = useRagCorpora(projectId)
  const { data: indexes } = useRagIndexes(rag.corpusId || undefined)
  const ready = (indexes ?? []).filter((index) => index.status === 'ready')
  const set = (patch: Partial<ChatRagSettings>) => onChange({ ...rag, ...patch })

  return (
    <div className="space-y-3 rounded-panel border border-line bg-surface-sunken p-3">
      <div className="flex items-start gap-2">
        <Library className="mt-0.5 h-4 w-4 shrink-0 text-signal" aria-hidden />
        <div className="space-y-1">
          <p className="text-xs font-semibold text-ink">{t('inference.rag.title')}</p>
          <p className="text-2xs leading-relaxed text-ink-muted">
            {t('inference.rag.description')}{' '}
            <Link
              to={guidePath('chatWithDocuments', i18n.language)}
              className="text-signal hover:underline"
            >
              {t('docs.readMore')}
            </Link>
          </p>
        </div>
      </div>
      <Field label={t('inference.rag.corpus')}>
        <Select
          value={rag.corpusId}
          aria-label={t('inference.rag.corpus')}
          onChange={(event) => set({ corpusId: event.target.value, indexId: '' })}
        >
          <option value="">{t('inference.rag.off')}</option>
          {(corpora?.items ?? []).map((corpus) => (
            <option key={corpus.id} value={corpus.id}>
              {corpus.name}
            </option>
          ))}
        </Select>
      </Field>
      {rag.corpusId && (
        <Field label={t('inference.rag.index')} hint={t('inference.rag.indexHint')}>
          <Select
            value={rag.indexId}
            aria-label={t('inference.rag.index')}
            onChange={(event) => set({ indexId: event.target.value })}
          >
            <option value="">—</option>
            {ready.map((index) => (
              <option key={index.id} value={index.id}>
                {index.label} · {index.model_ref}
              </option>
            ))}
          </Select>
        </Field>
      )}
      {enabled && (
        <>
          <div className="grid gap-3 sm:grid-cols-2">
            <Field label={t('inference.rag.mode')}>
              <Select
                value={rag.mode}
                aria-label={t('inference.rag.mode')}
                onChange={(event) => set({ mode: event.target.value as ChatRagSettings['mode'] })}
              >
                <option value="vector">{t('inference.rag.modes.vector')}</option>
                <option value="hybrid">{t('inference.rag.modes.hybrid')}</option>
                <option value="keyword">{t('inference.rag.modes.keyword')}</option>
              </Select>
            </Field>
            <Field label={t('inference.rag.topK')} hint={t('inference.rag.topKHint')}>
              <NumberField
                value={rag.topK}
                min={1}
                max={10}
                step={1}
                onValueChange={(next) => set({ topK: next })}
                aria-label={t('inference.rag.topK')}
              />
            </Field>
          </div>
          <Switch
            checked={rag.rerank}
            onChange={(event) => set({ rerank: event.target.checked })}
            label={t('inference.rag.rerank')}
            description={t('inference.rag.rerankHint')}
          />
          {rag.rerank && (
            <Field label={t('inference.rag.rerankTopN')}>
              <NumberField
                value={rag.rerankTopN}
                min={5}
                max={100}
                step={5}
                onValueChange={(next) => set({ rerankTopN: next })}
                aria-label={t('inference.rag.rerankTopN')}
              />
            </Field>
          )}
        </>
      )}
    </div>
  )
}
