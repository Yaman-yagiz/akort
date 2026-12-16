/**
 * Ham i18n anahtari taramasi.
 *
 * Cevirisi olmayan bir anahtar kullaniciya `datasets.modalities.image` gibi
 * gorunur. Bu yardimci render edilmis DOM'daki metinleri ve erisilebilirlik
 * niteliklerini (aria-label, title, placeholder) tarar.
 */
export const RAW_KEY = /^[a-z]+\.[a-zA-Z_.-]+$/

const ATTRIBUTES = ['aria-label', 'title', 'placeholder'] as const

export function findRawKeys(root: ParentNode = document.body): string[] {
  const found = new Set<string>()
  const walker = document.createTreeWalker(root as Node, NodeFilter.SHOW_TEXT)
  let node = walker.nextNode()
  while (node) {
    const text = node.textContent?.trim() ?? ''
    // Kod (`translate="no"`: dosya adi, log, komut) ceviri anahtari tasimaz;
    // `loglar.jsonl` gibi bir dosya adi anahtara benzer ama ceviri degildir.
    const code = node.parentElement?.closest('[translate="no"]')
    if (!code && RAW_KEY.test(text)) found.add(text)
    node = walker.nextNode()
  }
  root.querySelectorAll(ATTRIBUTES.map((name) => `[${name}]`).join(',')).forEach((element) => {
    for (const name of ATTRIBUTES) {
      const value = element.getAttribute(name)?.trim()
      if (value && RAW_KEY.test(value)) found.add(`${name}=${value}`)
    }
  })
  return [...found]
}
