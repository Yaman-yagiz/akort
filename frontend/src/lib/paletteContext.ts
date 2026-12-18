import { useEffect, useRef } from 'react'
import { create } from 'zustand'

/**
 * Page-specific command palette actions.
 *
 * Until now the palette was mostly navigation: to "promote this version" you
 * first had to go to the page and find the button. A page registers the
 * actions that make sense in its own context here (run the promotion gate,
 * export, download the compliance dossier); the palette shows them AT THE TOP.
 *
 * When the page closes its actions go too: seeing "promote this version"
 * while on another page would be misleading.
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

/** Registers the page's actions; removes them when the component unmounts. */
export function useContextCommands(owner: string, commands: ContextCommand[] | null) {
  const setCommands = usePaletteContextStore((state) => state.set)
  const clear = usePaletteContextStore((state) => state.clear)
  // Not re-registered unless the ids and labels change; the registered `run`
  // always calls the closure of the LATEST render. Previously the first
  // registration's closure stuck: on the run page, when the version arrived after
  // the checkpoints, "Degerlendir" in the palette still targeted the checkpoint
  // (the button targeted the version).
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
