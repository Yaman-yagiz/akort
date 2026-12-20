/// <reference types="vite/client" />

interface ImportMetaEnv {
  readonly VITE_API_BASE_URL?: string
  readonly VITE_API_PROXY_TARGET?: string
  /** 'true' in the browser demo build (src/demo): API answers come from a recording. */
  readonly VITE_DEMO?: string
  /** 'true' in a capture build (scripts/demo_capture.py): GET responses are recorded. */
  readonly VITE_DEMO_RECORD?: string
}

interface ImportMeta {
  readonly env: ImportMetaEnv
}

/** The app version from package.json (set by `define` in vite.config.ts / vitest.config.ts). */
declare const __APP_VERSION__: string
