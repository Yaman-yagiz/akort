/// <reference types="vite/client" />

interface ImportMetaEnv {
  readonly VITE_API_BASE_URL?: string
  readonly VITE_API_PROXY_TARGET?: string
}

interface ImportMeta {
  readonly env: ImportMetaEnv
}

/** The app version from package.json (set by `define` in vite.config.ts / vitest.config.ts). */
declare const __APP_VERSION__: string
