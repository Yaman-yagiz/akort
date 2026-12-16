import { useEffect, useRef } from 'react'
import { create } from 'zustand'

/**
 * Sayfaya ozgu komut paleti eylemleri.
 *
 * Palet bugune kadar agirlikla gezinmeydi: "bu versiyonu terfi et" demek
 * icin once sayfaya gidip dugmeyi bulmak gerekiyordu. Bir sayfa, kendi
 * baglaminda anlamli eylemleri (terfi kapisini calistir, disa aktar, uyum
 * dosyasini indir) buraya kaydeder; palet onlari EN USTTE gosterir.
 *
 * Sayfa kapaninca eylemleri de gider: baska bir sayfadayken "bu versiyonu
 * terfi et" gormek yaniltici olurdu.
 */
export interface ContextCommand {
  id: string
  label: string
  hint?: string
  run: () => void
}

interface PaletteContextState {
  owners: Record<string, ContextCommand[]>
  set: (owner: string, commands: ContextCommand[]) => void
  clear: (owner: string) => void
}

export const usePaletteContextStore = create<PaletteContextState>((set) => ({
  owners: {},
  set: (owner, commands) => set((state) => ({ owners: { ...state.owners, [owner]: commands } })),
  clear: (owner) =>
    set((state) => {
      const next = { ...state.owners }
      delete next[owner]
      return { owners: next }
    }),
}))

/** Sayfanin eylemlerini kaydeder; bilesen ayrilinca siler. */
export function useContextCommands(owner: string, commands: ContextCommand[] | null) {
  const setCommands = usePaletteContextStore((state) => state.set)
  const clear = usePaletteContextStore((state) => state.clear)
  // Kimlik ve etiketler degismedikce yeniden kaydedilmez; kayitli `run` ise
  // her zaman SON render'in kapanisini cagirir. Eskiden ilk kaydin kapanisi
  // kaliyordu: kosu sayfasinda versiyon checkpoint'lerden sonra gelince
  // paletteki "Degerlendir" hala checkpoint'i hedefliyordu (dugme versiyonu).
  const latest = useRef(commands)
  latest.current = commands
  const signature = commands?.map((command) => `${command.id}:${command.label}`).join('|') ?? ''
  useEffect(() => {
    if (!commands) return
    setCommands(
      owner,
      commands.map((command) => ({
        ...command,
        run: () => (latest.current?.find((item) => item.id === command.id) ?? command).run(),
      })),
    )
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [owner, signature, setCommands])
  useEffect(() => () => clear(owner), [owner, clear])
}
