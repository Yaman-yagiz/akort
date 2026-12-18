import { useEffect } from 'react'
import { useTranslation } from 'react-i18next'

/**
 * Browser tab title: "Page name · Product name".
 *
 * Previously `document.title` never changed: every tab, history entry and
 * bookmark carried the same fixed text, and a screen reader could not announce
 * a page change. Each page gets a title at the route level (App.tsx); when the
 * language changes, the title changes too.
 */
export const TITLE_SEPARATOR = ' · '

export function formatPageTitle(page: string | null | undefined, product: string): string {
  const name = page?.trim()
  if (!name || name === product) return product
  return `${name}${TITLE_SEPARATOR}${product}`
}

export function usePageTitle(page: string | null | undefined): void {
  const { t } = useTranslation()
  const product = t('app.name')
  useEffect(() => {
    document.title = formatPageTitle(page, product)
  }, [page, product])
}
