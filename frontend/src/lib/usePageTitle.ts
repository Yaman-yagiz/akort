import { useEffect } from 'react'
import { useTranslation } from 'react-i18next'

/**
 * Tarayici sekmesi basligi: "Sayfa adi · Urun adi".
 *
 * Eskiden `document.title` hic degismiyordu: her sekme, gecmis ve yer imi
 * ayni sabit metni tasiyordu ve ekran okuyucu sayfa degisimini
 * duyuramiyordu. Rota duzeyinde (App.tsx) her sayfa icin bir baslik
 * verilir; dil degisince baslik da degisir.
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
