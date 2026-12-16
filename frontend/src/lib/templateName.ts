import i18n from '@/i18n'

/**
 * Sablonun arayuz dilindeki adi (`trainingForm.templateNames.<key>`).
 *
 * Sunucu adi ASCII Turkce'dir ("Metin Siniflandirma") ve Ingilizce arayuzde
 * de Turkce gorunuyordu (docs/security.md, kilavuz denetimi). Cevirisi olmayan
 * yeni sablon sunucunun adiyla gorunur.
 */
export function templateName(template: { key: string; name: string }): string {
  const key = `trainingForm.templateNames.${template.key}`
  return i18n.exists(key) ? String(i18n.t(key as never)) : template.name
}
