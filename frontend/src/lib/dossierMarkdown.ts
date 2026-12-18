import i18n from '@/i18n'
import {
  dossierDisclaimer,
  dossierItemTitle,
  dossierRequirement,
  dossierSummaryText,
  nistTopic,
} from '@/lib/serverText'
import type { Dossier, DossierStatus } from '@/lib/types'

/**
 * Downloaded Markdown form of the compliance dossier, IN THE UI LANGUAGE.
 *
 * The server's `dossier.md` is ASCII Turkish (kept for API clients).
 * The UI builds a document with the same structure from the `/dossier/export`
 * response: item title, requirement, summary and NIST topic match the on-screen
 * translations; text declared by a person stays as is. Timestamps are in ISO
 * format (the document is for audit and must be language-independent).
 */

const STATUS_ORDER: DossierStatus[] = ['measured', 'declared', 'derived', 'missing', 'out_of_scope']

function t(key: string, options?: Record<string, unknown>): string {
  return String(i18n.t(key as never, options as never))
}

function statusLabel(status: DossierStatus): string {
  return t(`dossier.status.${status}`).toLocaleUpperCase(i18n.language)
}

/** Table cell: `|` and line breaks must not break the table. */
function cell(text: string): string {
  return text.replace(/\|/g, '\\|').replace(/\s*\n\s*/g, ' ')
}

/**
 * Missing code (`datasheet.cleaning`, `dataset.license`) in human language; the
 * SAME texts as the list in the promotion gate (models.gateGaps).
 */
export function dossierGapLabel(code: string): string {
  for (const [prefix, group] of [
    ['datasheet.', 'datasheetQuestions'],
    ['declarations.', 'declarationQuestions'],
  ] as const) {
    if (code.startsWith(prefix)) {
      const key = code.slice(prefix.length)
      return t(`models.gateGaps.${group}.${key}`, { defaultValue: key })
    }
  }
  return t(`models.gateGaps.items.${code.replace(/\./g, '_')}`, { defaultValue: code })
}

export function dossierMarkdown(dossier: Dossier): string {
  const head = dossier.model_version
  const { summary } = dossier
  const lines: string[] = [
    `# ${t('dossier.markdown.heading', { model: head.model, version: head.version_no })}`,
    '',
    `> ${dossierDisclaimer(dossier.disclaimer)}`,
    '',
    t('dossier.markdown.generated', {
      at: dossier.generated_at,
      schema: dossier.schema,
      status: t(`models.statuses.${head.status}`, { defaultValue: head.status }),
    }),
    '',
    `## ${t('dossier.markdown.summary')}`,
    '',
    `| ${t('dossier.state')} | ${t('dossier.items')} |`,
    '|---|---|',
    ...STATUS_ORDER.map((status) => `| ${statusLabel(status)} | ${summary.counts[status] ?? 0} |`),
    '',
    summary.complete
      ? `**${t('dossier.complete')}.**`
      : `**${t('dossier.incomplete')}:** ${summary.missing_items.join(', ')}`,
    '',
    `## ${t('dossier.markdown.annexItems')}`,
    '',
  ]
  for (const item of dossier.items) {
    lines.push(
      `### ${item.id} - ${dossierItemTitle(item)} · ${statusLabel(item.status)}`,
      '',
      `_${dossierRequirement(item)}_`,
      '',
      dossierSummaryText(item),
      '',
    )
    if (item.gaps.length > 0) {
      lines.push(`${t('dossier.gaps')}: ${item.gaps.map(dossierGapLabel).join(', ')}`, '')
    }
  }
  lines.push(
    `## ${t('dossier.nist')}`,
    '',
    `| ${t('dossier.subcategory')} | ${t('dossier.topic')} | ${t('dossier.items')} | ${t('dossier.state')} |`,
    '|---|---|---|---|',
  )
  for (const entry of dossier.nist_ai_rmf) {
    lines.push(
      `| ${entry.subcategory} | ${cell(nistTopic(entry))} | ${entry.items.join(', ') || '-'} | ${statusLabel(entry.status)} |`,
    )
  }
  lines.push('', `## ${t('dossier.promotion')}`, '')
  const { events } = dossier.promotion
  if (events.length === 0) lines.push(t('dossier.notPromoted'))
  for (const event of events) {
    const action = t(`audit.actions.${event.action}`, { defaultValue: event.action })
    const reason = event.override_reason
      ? ` · ${t('dossier.markdown.reason')}: ${event.override_reason}`
      : ''
    lines.push(`- ${event.ts} · ${action} · ${event.actor ?? '-'}${reason}`)
  }
  lines.push('')
  return lines.join('\n')
}
