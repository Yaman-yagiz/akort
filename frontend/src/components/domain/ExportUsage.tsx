import { Copy, Terminal } from 'lucide-react'
import { useTranslation } from 'react-i18next'
import { Badge, Button, Panel, PanelBody, PanelHeader, toast } from '@/components/ui'
import { copyText } from '@/lib/clipboard'
import { usageCommands, type UsageInput } from '@/lib/exportUsage'

/**
 * Copyable usage commands per target (Ollama, llama.cpp, Transformers, PEFT,
 * vLLM). If no command can be generated, the panel is not drawn.
 */
export function ExportUsage(props: UsageInput) {
  const { t } = useTranslation()
  const commands = usageCommands(props)
  if (commands.length === 0) return null
  return (
    <Panel>
      <PanelHeader
        title={t('insights.exports.usage')}
        description={t('insights.exports.usageHint')}
      />
      <PanelBody className="space-y-3">
        {commands.map((item, index) => (
          <div key={`${item.tool}-${index}`} className="space-y-1.5">
            <div className="flex items-center justify-between gap-2">
              <Badge tone="outline">
                <Terminal className="h-3 w-3" aria-hidden />
                {item.label}
              </Badge>
              <Button
                size="sm"
                variant="ghost"
                aria-label={`${t('insights.exports.copy')}: ${item.label}`}
                onClick={async () => {
                  if (await copyText(item.command)) toast('ok', t('insights.exports.copied'))
                  else toast('warn', t('app.copyFailed'))
                }}
              >
                <Copy className="h-3.5 w-3.5" />
                {t('insights.exports.copy')}
              </Button>
            </div>
            <pre className="overflow-x-auto whitespace-pre rounded-panel border border-line bg-surface-sunken px-3 py-2 font-mono text-2xs leading-relaxed text-ink">
              {item.command}
            </pre>
          </div>
        ))}
      </PanelBody>
    </Panel>
  )
}
