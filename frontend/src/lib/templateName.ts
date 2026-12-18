import i18n from '@/i18n'

/**
 * The template's name in the UI language (`trainingForm.templateNames.<key>`).
 *
 * The server name is ASCII Turkish ("Metin Siniflandirma") and showed up in
 * Turkish in the English UI too (docs/security.md, guide review). A new template
 * without a translation shows the server's name.
 */
export function templateName(template: { key: string; name: string }): string {
  const key = `trainingForm.templateNames.${template.key}`
  return i18n.exists(key) ? String(i18n.t(key as never)) : template.name
}
