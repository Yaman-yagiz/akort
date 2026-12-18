/**
 * Raw i18n key scan.
 *
 * A key without a translation shows to the user like `datasets.modalities.image`.
 * This helper scans the texts in the rendered DOM and the accessibility
 * attributes (aria-label, title, placeholder).
 */
export const RAW_KEY = /^[a-z]+\.[a-zA-Z_.-]+$/

const ATTRIBUTES = ['aria-label', 'title', 'placeholder'] as const

export function findRawKeys(root: ParentNode = document.body): string[] {
  const found = new Set<string>()
  const walker = document.createTreeWalker(root as Node, NodeFilter.SHOW_TEXT)
  let node = walker.nextNode()
  while (node) {
    const text = node.textContent?.trim() ?? ''
    // Code (`translate="no"`: file name, log, command) carries no translation key;
    // a file name like `loglar.jsonl` looks like a key but is not a translation.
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
