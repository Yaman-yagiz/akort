import { Component, type ErrorInfo, type ReactNode } from 'react'
import i18n from '@/i18n'
import { Button } from '@/components/ui'

interface State {
  error: Error | null
}

/** Beklenmeyen render hatalarinda uygulamanin tamamen carpmasini onler. */
export class ErrorBoundary extends Component<{ children: ReactNode }, State> {
  state: State = { error: null }

  static getDerivedStateFromError(error: Error): State {
    return { error }
  }

  componentDidCatch(error: Error, info: ErrorInfo): void {
    console.error('Arayuz hatasi:', error, info.componentStack)
  }

  render(): ReactNode {
    if (!this.state.error) return this.props.children
    return (
      <div className="flex h-full flex-col items-center justify-center gap-4 p-8 text-center">
        <h1 className="text-lg font-semibold text-ink">{i18n.t('app.error')}</h1>
        <pre className="max-w-xl overflow-auto rounded-panel border border-line bg-surface-sunken p-3 text-left font-mono text-2xs text-ink-muted">
          {this.state.error.message}
        </pre>
        <Button variant="primary" onClick={() => window.location.reload()}>
          {i18n.t('app.refresh')}
        </Button>
      </div>
    )
  }
}
