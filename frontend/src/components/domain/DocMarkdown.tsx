import { AlertTriangle, Cpu, Info, Lightbulb } from 'lucide-react'
import { Children, isValidElement, type ComponentType, type ReactNode } from 'react'
import ReactMarkdown, { type Components } from 'react-markdown'
import { Link } from 'react-router-dom'
import remarkGfm from 'remark-gfm'
import { rehypeHeadingIds } from '@/lib/docs'
import { cn } from '@/lib/utils'

/**
 * Markdown view of the guide chapters.
 *
 * Raw HTML is not processed (react-markdown default: escaped); the chapters
 * are files in the repository, but still no code can enter the page through
 * HTML. In-app links (`/app/...`) open with the router, others in a new tab.
 * Blockquotes such as `> **Ipucu:**` become coloured callouts.
 */

type CalloutKind = 'tip' | 'warn' | 'note' | 'tech'

const CALLOUTS: Record<
  string,
  { kind: CalloutKind; icon: ComponentType<{ className?: string }>; cls: string }
> = {
  'İpucu:': {
    kind: 'tip',
    icon: Lightbulb,
    cls: 'border-ok/35 bg-ok/6 [&_strong:first-child]:text-ok',
  },
  'Dikkat:': {
    kind: 'warn',
    icon: AlertTriangle,
    cls: 'border-warn/40 bg-warn/8 [&_strong:first-child]:text-warn',
  },
  'Not:': {
    kind: 'note',
    icon: Info,
    cls: 'border-info/35 bg-info/6 [&_strong:first-child]:text-info',
  },
  'Teknik ayrıntı:': {
    kind: 'tech',
    icon: Cpu,
    cls: 'border-signal/30 bg-signal/6 [&_strong:first-child]:text-signal',
  },
}
// The English guide uses the same four boxes.
CALLOUTS['Tip:'] = CALLOUTS['İpucu:']
CALLOUTS['Warning:'] = CALLOUTS['Dikkat:']
CALLOUTS['Note:'] = CALLOUTS['Not:']
CALLOUTS['Technical detail:'] = CALLOUTS['Teknik ayrıntı:']

/** Plain text of a React tree (for heading anchors and the callout label). */
function nodeText(node: ReactNode): string {
  if (node === null || node === undefined || typeof node === 'boolean') return ''
  if (typeof node === 'string' || typeof node === 'number') return String(node)
  if (Array.isArray(node)) return node.map(nodeText).join('')
  if (isValidElement<{ children?: ReactNode }>(node)) return nodeText(node.props.children)
  return ''
}

function heading(level: 1 | 2 | 3 | 4) {
  const Tag = `h${level}` as const
  const styles = {
    1: 'mb-3 text-2xl font-semibold tracking-tight text-ink',
    2: 'mt-10 mb-3 border-b border-line pb-1.5 text-lg font-semibold tracking-tight text-ink',
    3: 'mt-7 mb-2 text-base font-semibold text-ink',
    4: 'mt-5 mb-1.5 text-sm font-semibold text-ink',
  }
  // `id` comes from the rehype plugin: headings with the same text are made unique.
  return function Heading({ children, id }: { children?: ReactNode; id?: string }) {
    return (
      <Tag id={id} className={cn('group scroll-mt-4', styles[level])}>
        {children}
        {level > 1 && (
          <a
            href={`#${id}`}
            aria-hidden
            tabIndex={-1}
            className="ml-2 text-ink-faint no-underline opacity-0 transition-opacity group-hover:opacity-100"
          >
            #
          </a>
        )}
      </Tag>
    )
  }
}

const components: Components = {
  h1: heading(1),
  h2: heading(2),
  h3: heading(3),
  h4: heading(4),
  p: ({ children }) => <p className="my-3 leading-relaxed text-ink">{children}</p>,
  a: ({ href = '', children }) => {
    // An unsafe address (e.g. `javascript:`) is empty after sanitizing: plain text.
    if (!href) return <span>{children}</span>
    if (href.startsWith('/app')) {
      return (
        <Link to={href} className="text-signal underline-offset-2 hover:underline">
          {children}
        </Link>
      )
    }
    if (href.startsWith('#')) {
      return (
        <a href={href} className="text-signal underline-offset-2 hover:underline">
          {children}
        </a>
      )
    }
    return (
      <a
        href={href}
        target="_blank"
        rel="noreferrer noopener"
        className="text-signal underline-offset-2 hover:underline"
      >
        {children}
      </a>
    )
  },
  ul: ({ children }) => <ul className="my-3 list-disc space-y-1.5 pl-6 text-ink">{children}</ul>,
  ol: ({ children }) => <ol className="my-3 list-decimal space-y-1.5 pl-6 text-ink">{children}</ol>,
  li: ({ children }) => <li className="pl-1 leading-relaxed marker:text-ink-faint">{children}</li>,
  strong: ({ children }) => <strong className="font-semibold text-ink">{children}</strong>,
  hr: () => <hr className="my-8 border-line" />,
  code: ({ children, className }) => (
    <code
      translate="no"
      className={cn(
        className,
        'rounded-sm border border-line bg-surface-sunken px-1 py-px font-mono text-[0.85em] text-ink',
      )}
    >
      {children}
    </code>
  ),
  pre: ({ children }) => (
    <pre
      translate="no"
      className="my-4 overflow-x-auto rounded-panel border border-line bg-surface-sunken p-3 font-mono text-xs leading-relaxed text-ink [&_code]:border-0 [&_code]:bg-transparent [&_code]:p-0 [&_code]:text-xs"
    >
      {children}
    </pre>
  ),
  table: ({ children }) => (
    <div className="my-4 overflow-x-auto rounded-panel border border-line">
      <table className="w-full border-collapse text-left text-xs">{children}</table>
    </div>
  ),
  thead: ({ children }) => <thead className="bg-surface-sunken">{children}</thead>,
  th: ({ children }) => (
    <th className="border-b border-line px-3 py-2 align-bottom font-semibold text-ink">
      {children}
    </th>
  ),
  td: ({ children }) => (
    <td className="border-b border-line/60 px-3 py-2 align-top leading-relaxed text-ink">
      {children}
    </td>
  ),
  blockquote: ({ children }) => {
    const label = Object.keys(CALLOUTS).find((key) =>
      nodeText(Children.toArray(children)).trimStart().startsWith(key),
    )
    const callout = label ? CALLOUTS[label] : undefined
    if (!callout) {
      return (
        <blockquote className="my-4 border-l-2 border-line-strong pl-4 text-ink-muted">
          {children}
        </blockquote>
      )
    }
    const Icon = callout.icon
    return (
      <aside
        data-callout={callout.kind}
        className={cn('my-4 flex gap-3 rounded-panel border px-3.5 py-1 [&_p]:my-2', callout.cls)}
      >
        <Icon className="mt-3 h-4 w-4 shrink-0 text-ink-muted" aria-hidden />
        <div className="min-w-0 flex-1">{children}</div>
      </aside>
    )
  },
}

export function DocMarkdown({ source }: { source: string }) {
  return (
    <div className="text-sm">
      <ReactMarkdown
        remarkPlugins={[remarkGfm]}
        rehypePlugins={[rehypeHeadingIds]}
        components={components}
      >
        {source}
      </ReactMarkdown>
    </div>
  )
}
