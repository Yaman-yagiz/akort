/**
 * How a log line looks in a terminal.
 *
 * Progress bars such as tqdm rewrite the line from the start with `\r`; the
 * newline (`\n`) only arrives when the bar closes. A line captured in the host
 * process (local-process) therefore carries hundreds of updates back to back,
 * separated by `\r`; printed as is, the updates pile on top of each other. Like
 * a terminal, only the LAST update is shown. The server already stores new
 * lines this way; this is for old records.
 */
// eslint-disable-next-line no-control-regex -- the escape sequence is exactly the ESC character
const ANSI_ESCAPE = /\x1b\[[0-?]*[ -/]*[@-~]|\x1b[@-Z\\-_]/g

export function terminalLine(raw: string): string {
  // Cursor/colour escape sequences (tqdm's `ESC[A`) show up on screen as "[A".
  const message = raw.includes('\x1b') ? raw.replace(ANSI_ESCAPE, '') : raw
  if (!message.includes('\r')) return message
  const segments = message.split('\r')
  for (let index = segments.length - 1; index >= 0; index -= 1) {
    const segment = segments[index]!
    if (segment.trim()) return segment
  }
  return ''
}
