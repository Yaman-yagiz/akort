import { CheckCircle2, Circle, Wand2 } from 'lucide-react'
import { useTranslation } from 'react-i18next'
import { Alert, Button } from '@/components/ui'
import { issueText } from '@/lib/serverText'
import { describeFix, type FixableIssue } from '@/lib/trainingForm'
import { cn } from '@/lib/utils'

export interface ChecklistItem {
  key: string
  label: string
  done: boolean
  /** Clicking a missing item goes to the related section. */
  targetId?: string
}

/**
 * Presentation of the preflight result to the user (R5a + R6).
 *
 * - Things the user has not CHOSEN yet are not errors but missing items: a
 *   neutral checklist (icon + text; colour alone carries no meaning).
 * - A red warning is shown only if one of the user's CHOICES fails the
 *   preflight; if the problem can be solved by changing the config, the
 *   server's structural patch is applied in one click with `[Uygula]`.
 */
export function PreflightFixList({
  checklist,
  blocking,
  warnings,
  infos,
  onApplyFix,
  onJump,
}: {
  checklist: ChecklistItem[]
  blocking: FixableIssue[]
  warnings: FixableIssue[]
  infos: FixableIssue[]
  onApplyFix: (fix: Record<string, unknown>) => void
  onJump?: (targetId: string) => void
}) {
  const { t } = useTranslation()

  function fixAction(issue: FixableIssue) {
    if (!issue.fix || Object.keys(issue.fix).length === 0) return undefined
    const fix = issue.fix
    return (
      <Button
        size="sm"
        variant="secondary"
        onClick={() => onApplyFix(fix)}
        aria-label={`${t('trainingForm.fix.apply')}: ${describeFix(fix)}`}
      >
        <Wand2 className="h-3.5 w-3.5" aria-hidden />
        {t('trainingForm.fix.apply')}
      </Button>
    )
  }

  function body(issue: FixableIssue) {
    return (
      <>
        <p>{issueText(issue)}</p>
        {issue.fix && Object.keys(issue.fix).length > 0 && (
          <p className="mt-1 wrap-break-word font-mono text-2xs text-ink-faint">
            {t('trainingForm.fix.label', { changes: describeFix(issue.fix) })}
          </p>
        )}
      </>
    )
  }

  const missingCount = checklist.filter((item) => !item.done).length

  return (
    <div className="space-y-2.5">
      <div>
        <p className="label-caps mb-1.5">
          {t('trainingForm.checklist.title')}
          {missingCount > 0 && (
            <span className="ml-1.5 font-mono normal-case text-ink-faint">
              {t('trainingForm.checklist.remaining', { count: missingCount })}
            </span>
          )}
        </p>
        <ul className="space-y-1" aria-label={t('trainingForm.checklist.title')}>
          {checklist.map((item) => (
            <li key={item.key} className="flex items-center gap-2 text-xs">
              {item.done ? (
                <CheckCircle2 className="h-3.5 w-3.5 shrink-0 text-ok" aria-hidden />
              ) : (
                <Circle className="h-3.5 w-3.5 shrink-0 text-ink-faint" aria-hidden />
              )}
              <span className="sr-only">
                {item.done ? t('trainingForm.checklist.done') : t('trainingForm.checklist.missing')}
                :{' '}
              </span>
              {!item.done && item.targetId && onJump ? (
                <button
                  type="button"
                  onClick={() => onJump(item.targetId!)}
                  className="text-left text-ink-muted underline-offset-2 hover:text-ink hover:underline"
                >
                  {item.label}
                </button>
              ) : (
                <span className={cn(item.done ? 'text-ink' : 'text-ink-muted')}>{item.label}</span>
              )}
            </li>
          ))}
        </ul>
      </div>

      {blocking.map((issue) => (
        <Alert
          key={issue.code}
          tone="danger"
          title={t('training.preflightBlocked')}
          actions={fixAction(issue)}
        >
          {body(issue)}
        </Alert>
      ))}
      {warnings.map((issue) => (
        <Alert key={issue.code} tone="warn" actions={fixAction(issue)}>
          {body(issue)}
        </Alert>
      ))}
      {infos.map((issue) => (
        <Alert key={issue.code} tone="info">
          {issueText(issue)}
        </Alert>
      ))}
    </div>
  )
}
