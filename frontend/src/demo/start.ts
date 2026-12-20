import { BASE_URL, tokenStorage } from '@/lib/api'
import { installDemoFetch, type Recording } from './demoApi'

/**
 * Starts the browser demo before the first render: loads the recorded responses
 * (a chunk of their own, fetched only by the demo build) and signs in as the
 * recorded demo user, so the app opens on the dashboard instead of the login page.
 */
export async function startDemo(): Promise<void> {
  const recording = (await import('./recording.json')).default as unknown as Recording
  installDemoFetch(recording, BASE_URL)
  tokenStorage.set({ access_token: 'demo', refresh_token: 'demo' })
}
