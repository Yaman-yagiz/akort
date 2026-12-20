import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import React from 'react'
import ReactDOM from 'react-dom/client'
import { BrowserRouter, HashRouter } from 'react-router-dom'
import { App } from './App'
import { ErrorBoundary } from './components/layout/ErrorBoundary'
import { i18nReady } from './i18n'
import './styles/index.css'

const queryClient = new QueryClient({
  defaultOptions: {
    queries: {
      retry: (failureCount, error) => {
        const status = (error as { status?: number }).status
        if (status && status >= 400 && status < 500) return false
        return failureCount < 2
      },
      staleTime: 15_000,
      refetchOnWindowFocus: false,
    },
  },
})

/**
 * The browser demo answers the API from a recording, a capture build records it
 * (src/demo). Both are separate builds; in the normal build these branches are
 * constant-false and the demo code is not bundled.
 */
async function prepareDemo(): Promise<void> {
  if (import.meta.env.VITE_DEMO === 'true') {
    const { startDemo } = await import('./demo/start')
    await startDemo()
  } else if (import.meta.env.VITE_DEMO_RECORD === 'true') {
    const [{ installDemoRecorder }, { BASE_URL }] = await Promise.all([
      import('./demo/demoApi'),
      import('./lib/api'),
    ])
    installDemoRecorder(BASE_URL)
  }
}

// The demo is a set of static files below /akort/demo/ on the documentation website.
// GitHub Pages has one 404 page for the whole site, so a reloaded deep link would land
// on it; the demo keeps its route after `#` instead.
const routed =
  import.meta.env.VITE_DEMO === 'true' ? (
    <HashRouter>
      <App />
    </HashRouter>
  ) : (
    <BrowserRouter>
      <App />
    </BrowserRouter>
  )

// Nothing is drawn before the start language's dictionary loads (otherwise English showed first).
void Promise.all([i18nReady, prepareDemo()]).then(() =>
  ReactDOM.createRoot(document.getElementById('root')!).render(
    <React.StrictMode>
      <ErrorBoundary>
        <QueryClientProvider client={queryClient}>{routed}</QueryClientProvider>
      </ErrorBoundary>
    </React.StrictMode>,
  ),
)
