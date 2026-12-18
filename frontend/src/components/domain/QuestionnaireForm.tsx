import { useMemo, useState } from 'react'
import { useTranslation } from 'react-i18next'
import { Badge, Button, Checkbox, Panel, PanelBody, PanelHeader, Textarea } from '@/components/ui'
import type { QuestionnaireAnswers } from '@/hooks/queries'
import { questionText, sectionText, type QuestionnaireKind } from '@/lib/serverText'
import type { Questionnaire } from '@/lib/types'

/**
 * Declaration form: SHARED by the dataset datasheet and the model declarations.
 *
 * With two separate forms, one would accept "uygulanmaz" (not applicable) and the
 * other would not. Only CHANGED fields are sent: a field left empty must not
 * overwrite an answer someone else just wrote.
 *
 * A question marked "uygulanmaz" requires a reason. A "uygulanmaz" without a
 * reason would be a shortcut to skip a required field; the server rejects it
 * too.
 *
 * Question and section texts are ASCII Turkish on the server; the UI builds them
 * in its own language from the question key (`questionText.<kind>.<key>`).
 */
export function QuestionnaireForm({
  kind,
  questionnaire,
  onSave,
  saving,
  title,
}: {
  kind: QuestionnaireKind
  questionnaire: Questionnaire
  /** If it returns a Promise, the draft is cleared only when the save succeeds. */
  onSave: (answers: QuestionnaireAnswers) => Promise<unknown> | void
  saving?: boolean
  title: string
}) {
  const { t } = useTranslation()
  const [draft, setDraft] = useState<Record<string, { answer: string; not_applicable: boolean }>>(
    {},
  )

  const sections = useMemo(() => {
    const grouped = new Map<string, Questionnaire['questions']>()
    for (const question of questionnaire.questions) {
      const section = question.section_key ?? question.section
      grouped.set(section, [...(grouped.get(section) ?? []), question])
    }
    return [...grouped.entries()]
  }, [questionnaire.questions])

  const dirtyKeys = Object.keys(draft)
  const missing = new Set(questionnaire.completeness.missing)

  function current(key: string) {
    const question = questionnaire.questions.find((q) => q.key === key)
    return (
      draft[key] ?? {
        answer: question?.answer ?? '',
        not_applicable: question?.not_applicable ?? false,
      }
    )
  }

  function update(key: string, patch: Partial<{ answer: string; not_applicable: boolean }>) {
    setDraft((previous) => ({ ...previous, [key]: { ...current(key), ...patch } }))
  }

  function save() {
    const answers: QuestionnaireAnswers = {}
    for (const key of dirtyKeys) {
      const value = draft[key]!
      answers[key] = value.answer.trim()
        ? { answer: value.answer, not_applicable: value.not_applicable }
        : null
    }
    const pending = onSave(answers)
    // Answers typed into a rejected save are not lost: the draft used to be cleared
    // before the request finished, and after a rejection the user retyped everything.
    if (!pending) {
      setDraft({})
      return
    }
    // The rejection notice is the caller's (toast); here only the draft is kept.
    pending.then(() => setDraft({})).catch(() => undefined)
  }

  const { answered, required, complete } = questionnaire.completeness

  return (
    <Panel>
      <PanelHeader
        title={title}
        actions={
          <div className="flex items-center gap-2">
            <Badge tone={complete ? 'ok' : 'warn'} data-testid="questionnaire-completeness">
              {answered}/{required} {t('questionnaire.required')}
            </Badge>
            <Button
              size="sm"
              variant="primary"
              disabled={dirtyKeys.length === 0}
              loading={saving}
              onClick={save}
            >
              {t('app.save')}
            </Button>
          </div>
        }
      />
      <PanelBody className="space-y-5">
        {sections.map(([section, questions]) => (
          <section key={section} className="space-y-3">
            <h3 className="label-caps">{sectionText(questions[0]!)}</h3>
            {questions.map((question) => {
              const value = current(question.key)
              const id = `q-${question.key}`
              return (
                <div key={question.key} className="space-y-1.5">
                  <label htmlFor={id} className="flex items-start gap-2 text-xs text-ink">
                    <span className="flex-1">
                      {questionText(kind, question)}
                      {question.required && <span className="ml-1 text-danger">*</span>}
                    </span>
                    {question.annex_xi && (
                      <Badge tone="outline" title={t('questionnaire.annexHint')}>
                        {t('questionText.annexBadge', { item: question.annex_xi })}
                      </Badge>
                    )}
                    {missing.has(question.key) && (
                      <Badge tone="warn">{t('questionnaire.unanswered')}</Badge>
                    )}
                  </label>
                  <Textarea
                    id={id}
                    value={value.answer}
                    rows={2}
                    className="font-sans text-sm"
                    placeholder={
                      value.not_applicable
                        ? t('questionnaire.notApplicableReason')
                        : t('questionnaire.answerPlaceholder')
                    }
                    onChange={(event) => update(question.key, { answer: event.target.value })}
                  />
                  <Checkbox
                    label={t('questionnaire.notApplicable')}
                    checked={value.not_applicable}
                    onChange={(event) =>
                      update(question.key, { not_applicable: event.target.checked })
                    }
                  />
                </div>
              )
            })}
          </section>
        ))}
      </PanelBody>
    </Panel>
  )
}
