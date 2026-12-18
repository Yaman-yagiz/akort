import { docLanguage, type DocLanguage } from '@/lib/docs'

/**
 * Guide sections the app links to ("Read more"). Headings, and so their anchors, differ
 * between the English and the Turkish guide, so each section names its anchor in both;
 * `guideSections.test.ts` checks that every anchor exists in its chapter.
 */
export const GUIDE_SECTIONS = {
  overfitting: {
    slug: 'egitim-parametreleri',
    anchors: {
      en: 'validation-loss-is-rising-overfitting',
      tr: 'dogrulama-kaybi-yukseliyor-asiri-ogrenme',
    },
  },
  instructionMix: {
    slug: 'egitim-parametreleri',
    anchors: {
      en: 'instruction-retention-mix-instruction-mix',
      tr: 'talimat-koruma-karisimi-instruction-mix',
    },
  },
  instructionGuard: {
    slug: 'egitim-parametreleri',
    anchors: {
      en: 'instruction-following-guard-instruction-guard',
      tr: 'talimat-izleme-korumasi-instruction-guard',
    },
  },
  chatWithDocuments: {
    slug: 'rag',
    anchors: { en: 'chat-with-documents', tr: 'belgelerle-sohbet' },
  },
  instructionProbe: {
    slug: 'cikarim',
    anchors: { en: 'instruction-probe', tr: 'talimat-izleme-sinamasi' },
  },
} as const satisfies Record<string, { slug: string; anchors: Record<DocLanguage, string> }>

export type GuideSection = keyof typeof GUIDE_SECTIONS

/** Link to a guide section in the guide of `language`. */
export function guidePath(section: GuideSection, language: string | undefined): string {
  const { slug, anchors } = GUIDE_SECTIONS[section]
  return `/app/docs/${slug}#${anchors[docLanguage(language)]}`
}
