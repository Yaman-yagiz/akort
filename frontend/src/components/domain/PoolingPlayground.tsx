import { Sigma } from 'lucide-react'
import { useState } from 'react'
import { useTranslation } from 'react-i18next'
import { Link } from 'react-router-dom'
import { Alert, Button, Field, Panel, PanelBody, PanelHeader, Textarea } from '@/components/ui'
import { ApiError, api } from '@/lib/api'
import type { InferenceSession } from '@/lib/types'
import { useAuthStore } from '@/store/auth'
import { guidePath } from '@/lib/guideSections'

function cosine(a: number[], b: number[]): number {
  let dot = 0
  let na = 0
  let nb = 0
  for (let i = 0; i < a.length; i += 1) {
    dot += a[i] * b[i]
    na += a[i] * a[i]
    nb += b[i] * b[i]
  }
  return na && nb ? dot / Math.sqrt(na * nb) : 0
}

/**
 * Embedding / reranking session: direct testing instead of chat. Chat with
 * documents uses this session (embedding the query, scoring the candidates).
 */
export function PoolingPlayground({ session }: { session: InferenceSession }) {
  const { t, i18n } = useTranslation()
  const mode = session.source_json?.pooling_mode === 'rerank' ? 'rerank' : 'embed'
  const canUse = useAuthStore((state) => state.can('inference:use', session.project_id))
  const [first, setFirst] = useState('')
  const [second, setSecond] = useState('')
  const [result, setResult] = useState<string[] | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [busy, setBusy] = useState(false)
  const base = `/v1/inference/sessions/${session.id}/v1`

  async function run() {
    setError(null)
    setResult(null)
    setBusy(true)
    try {
      if (mode === 'embed') {
        const data = await api.post<{ data: Array<{ embedding: number[] }> }>(
          `${base}/embeddings`,
          { input: [first, second] },
        )
        const [a, b] = data.data.map((item) => item.embedding)
        setResult([
          t('inference.pooling.similarity', { value: cosine(a, b).toFixed(4) }),
          t('inference.pooling.dimensions', { count: a.length }),
        ])
      } else {
        const documents = second
          .split('\n')
          .map((line) => line.trim())
          .filter(Boolean)
        const data = await api.post<{ results: Array<{ index: number; relevance_score: number }> }>(
          `${base}/rerank`,
          { query: first, documents },
        )
        setResult(
          data.results.map(
            (item) => `${item.relevance_score.toFixed(4)} · ${documents[item.index]}`,
          ),
        )
      }
    } catch (exception) {
      setError(exception instanceof ApiError ? exception.message : t('errors.unknown'))
    } finally {
      setBusy(false)
    }
  }

  return (
    <Panel>
      <PanelHeader
        title={t(`inference.pooling.${mode}Title` as never)}
        description={t(`inference.pooling.${mode}Description` as never)}
      />
      <PanelBody className="space-y-3">
        <p className="text-2xs text-ink-faint">
          {t('inference.pooling.usedBy')}{' '}
          <Link
            to={guidePath('chatWithDocuments', i18n.language)}
            className="text-signal hover:underline"
          >
            {t('docs.readMore')}
          </Link>
        </p>
        <Field label={t(`inference.pooling.${mode}First` as never)}>
          <Textarea rows={2} value={first} onChange={(event) => setFirst(event.target.value)} />
        </Field>
        <Field
          label={t(`inference.pooling.${mode}Second` as never)}
          hint={mode === 'rerank' ? t('inference.pooling.oneLineEach') : undefined}
        >
          <Textarea
            rows={mode === 'rerank' ? 5 : 2}
            value={second}
            onChange={(event) => setSecond(event.target.value)}
          />
        </Field>
        {error && <Alert tone="danger">{error}</Alert>}
        {!canUse && (
          <Alert tone="info">
            {t('errors.permission_denied', { permission: t('permissions.inference.use') })}
          </Alert>
        )}
        <Button
          variant="primary"
          disabled={!canUse || session.status !== 'ready' || !first.trim() || !second.trim()}
          loading={busy}
          onClick={() => void run()}
        >
          <Sigma className="h-3.5 w-3.5" aria-hidden />
          {t(`inference.pooling.${mode}Run` as never)}
        </Button>
        {result && (
          <ul className="space-y-1 font-mono text-2xs text-ink" data-testid="pooling-result">
            {result.map((line) => (
              <li key={line}>{line}</li>
            ))}
          </ul>
        )}
      </PanelBody>
    </Panel>
  )
}
