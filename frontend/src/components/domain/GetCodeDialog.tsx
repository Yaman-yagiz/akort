import { Check, Copy, KeyRound, Terminal } from 'lucide-react'
import { useMemo, useState } from 'react'
import { useTranslation } from 'react-i18next'
import { Link } from 'react-router-dom'
import { Alert, Button, Dialog, SegmentedControl, toast } from '@/components/ui'
import { copyText } from '@/lib/clipboard'
import { apiRoot, curlSnippet, pythonSnippet } from '@/lib/trainingForm'

/**
 * "Kodu al" (R25): the API equivalent of the setup in the form.
 *
 * The body is the SAME object the "Kuyruga al" button sends (`buildJobBody`);
 * the UI and the API cannot drift apart. The token VALUE appears in no
 * snippet: it is read from the `$AKORT_TOKEN` environment variable, and a
 * link shows where to create the token.
 */
export function GetCodeDialog({
  open,
  onClose,
  body,
  previewPending,
}: {
  open: boolean
  onClose: () => void
  body: Record<string, unknown>
  previewPending: boolean
}) {
  const { t } = useTranslation()
  const [language, setLanguage] = useState<'curl' | 'python'>('curl')
  const [copied, setCopied] = useState(false)

  const code = useMemo(() => {
    const options = {
      apiRoot: apiRoot(),
      previewPending,
      tokenHint: t('trainingForm.code.tokenHint'),
      previewHint: t('trainingForm.code.previewHint'),
    }
    return language === 'curl' ? curlSnippet(body, options) : pythonSnippet(body, options)
  }, [body, language, previewPending, t])

  async function copy() {
    if (await copyText(code)) {
      setCopied(true)
      setTimeout(() => setCopied(false), 1500)
    } else {
      toast('warn', t('app.copyFailed'))
    }
  }

  return (
    <Dialog
      open={open}
      onClose={onClose}
      size="lg"
      title={t('trainingForm.code.title')}
      description={t('trainingForm.code.description')}
      footer={
        <>
          <Link to="/app/settings">
            <Button size="sm" variant="ghost">
              <KeyRound className="h-3.5 w-3.5" aria-hidden />
              {t('trainingForm.code.createToken')}
            </Button>
          </Link>
          <Button size="sm" variant="primary" onClick={copy}>
            {copied ? (
              <Check className="h-3.5 w-3.5" aria-hidden />
            ) : (
              <Copy className="h-3.5 w-3.5" aria-hidden />
            )}
            {copied ? t('trainingForm.code.copied') : t('app.copy')}
          </Button>
        </>
      }
    >
      <div className="space-y-3">
        <SegmentedControl
          size="sm"
          aria-label={t('trainingForm.code.language')}
          value={language}
          onValueChange={setLanguage}
          options={[
            {
              value: 'curl',
              label: 'curl',
              icon: <Terminal className="h-3.5 w-3.5" aria-hidden />,
            },
            { value: 'python', label: 'Python (httpx)' },
          ]}
        />
        <Alert tone="security">{t('trainingForm.code.tokenNote')}</Alert>
        <pre
          data-testid="get-code-snippet"
          className="max-h-104 overflow-auto rounded-panel border border-line bg-surface-sunken p-3 font-mono text-2xs leading-relaxed text-ink"
        >
          {code}
        </pre>
      </div>
    </Dialog>
  )
}
