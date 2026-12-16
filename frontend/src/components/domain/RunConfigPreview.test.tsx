import { cleanup, fireEvent, screen, waitFor, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { afterEach, describe, expect, it, vi } from 'vitest'
import { useToastStore } from '@/components/ui/feedback'
import i18n from '@/i18n'
import { renderWithProviders } from '@/test/utils'
import { RunConfigPreview } from './RunConfigPreview'
import type { RunPreview } from '@/lib/types'

// Sunucunun ag cikisi kapali (local-docker, kisitli S3 kimligi) yaniti.
function preview(overrides: Partial<RunPreview> = {}): RunPreview {
  return {
    config_json: { template: 'llm-sft-lora' },
    container: {
      image: 'akort/train-llm:1',
      entrypoint: 'python -u /app/train.py',
      requires_gpu: true,
      queue: 'gpu',
      user: 'trainer (uid 1000)',
      network: 'Ag cikisi kapali: is internete cikisi olmayan `akort_isolated` aginda kosar.',
      network_item: {
        code: 'egress_isolated',
        message: 'Ag cikisi kapali: is internete cikisi olmayan `akort_isolated` aginda kosar.',
        detail: { network: 'akort_isolated' },
      },
      mounts: [{ host: '/srv/akort/<run-kimligi>', container: '/workspace', mode: 'rw' }],
      workdir: '/workspace',
      exit_codes: { '0': 'basari', '2': 'OOM' },
    },
    environment: [
      {
        name: 'AWS_ACCESS_KEY_ID',
        value: null,
        secret: true,
        note: 'Is basina gecici ve yalnizca bu isin onekine yetkili kimlik (MinIO STS).',
        note_code: 's3_scoped',
      },
      { name: 'AWS_SESSION_TOKEN', value: null, secret: true },
      {
        name: 'HF_HUB_OFFLINE',
        value: '1',
        secret: false,
        note: 'Ag cikisi kapali; model yalnizca onbellekten okunur.',
        note_code: 'hf_offline',
      },
    ],
    notes: ['Sir degerleri gosterilmez; yalnizca hangi degiskenin gecirildigi belirtilir.'],
    note_items: [
      {
        code: 'secrets_hidden',
        message: 'Sir degerleri gosterilmez; yalnizca hangi degiskenin gecirildigi belirtilir.',
      },
    ],
    ...overrides,
  }
}

afterEach(async () => {
  // Dil degisikligi takili bilesene yeniden cizim tetiklemesin.
  cleanup()
  await i18n.changeLanguage('tr')
})

async function openTab(name: string) {
  const group = screen.getByRole('radiogroup')
  await userEvent.click(within(group).getByRole('radio', { name }))
}

describe('RunConfigPreview', () => {
  it('ag kurali, ortam notlari, cikis kodlari ve notlar arayuz dilinde', async () => {
    // Bu metinler sunucuda ASCII Turkce; Ingilizce arayuzde Turkce gorunuyordu.
    await i18n.changeLanguage('en')
    renderWithProviders(<RunConfigPreview preview={preview()} />)

    expect(screen.getByText(/Secret values are not shown/)).toBeInTheDocument()

    await openTab('Container')
    expect(screen.getByText(/runs on the `akort_isolated` network/)).toBeInTheDocument()
    expect(screen.getByText(/out of memory \(OOM\)/)).toBeInTheDocument()
    expect(screen.getByText(/success/)).toBeInTheDocument()

    await openTab('Environment')
    expect(screen.getByText(/authorized only for this job’s prefix/)).toBeInTheDocument()
    expect(screen.getByText(/read only from the cache/)).toBeInTheDocument()
    expect(screen.queryByText(/Ag cikisi/)).not.toBeInTheDocument()
  })

  it('kodsuz eski yanitta sunucunun metnini gosterir', async () => {
    await i18n.changeLanguage('en')
    const legacy = preview({ note_items: undefined })
    legacy.container.network_item = undefined
    legacy.environment = [{ name: 'HF_TOKEN', value: null, secret: true, note: 'Eski not.' }]
    renderWithProviders(<RunConfigPreview preview={legacy} />)

    expect(screen.getByText(/Sir degerleri gosterilmez/)).toBeInTheDocument()
    await openTab('Container')
    expect(screen.getByText(/akort_isolated/)).toHaveTextContent('Ag cikisi kapali')
    await openTab('Environment')
    expect(screen.getByText('Eski not.')).toBeInTheDocument()
  })

  it('config.json kopyalanir (olmazsa nedeni soylenir) ve dosya olarak indirilir', async () => {
    const writeText = vi.fn().mockResolvedValueOnce(undefined).mockRejectedValue(new Error('izin'))
    Object.defineProperty(navigator, 'clipboard', { value: { writeText }, configurable: true })
    Object.defineProperty(document, 'execCommand', { value: () => false, configurable: true })
    const original = { create: URL.createObjectURL, revoke: URL.revokeObjectURL }
    URL.createObjectURL = vi.fn(() => 'blob:config')
    URL.revokeObjectURL = vi.fn()
    const downloads: string[] = []
    const click = vi.spyOn(HTMLAnchorElement.prototype, 'click').mockImplementation(function (
      this: HTMLAnchorElement,
    ) {
      downloads.push(this.download)
    })
    useToastStore.setState({ toasts: [] })
    try {
      renderWithProviders(<RunConfigPreview preview={preview()} />)
      // Kullanici olayi kitapliginin pano taklidi devreye girmesin diye fireEvent.
      fireEvent.click(screen.getByRole('button', { name: i18n.t('app.copy') }))
      await waitFor(() =>
        expect(writeText).toHaveBeenCalledWith(
          JSON.stringify({ template: 'llm-sft-lora' }, null, 2),
        ),
      )
      // "Kopyalandi" isareti kisa sure sonra kopyala simgesine doner.
      const copyButton = screen.getByRole('button', { name: i18n.t('app.copy') })
      await waitFor(() => expect(copyButton.querySelector('.lucide-check')).not.toBeNull())
      await waitFor(() => expect(copyButton.querySelector('.lucide-check')).toBeNull(), {
        timeout: 2500,
      })
      fireEvent.click(screen.getByRole('button', { name: i18n.t('app.copy') }))
      await waitFor(() =>
        expect(useToastStore.getState().toasts.at(-1)).toMatchObject({
          tone: 'warn',
          title: i18n.t('app.copyFailed'),
        }),
      )

      fireEvent.click(screen.getByRole('button', { name: i18n.t('app.download') }))
      expect(downloads).toEqual(['config.json'])
      expect(URL.revokeObjectURL).toHaveBeenCalledWith('blob:config')
    } finally {
      click.mockRestore()
      URL.createObjectURL = original.create
      URL.revokeObjectURL = original.revoke
      Reflect.deleteProperty(navigator, 'clipboard')
      Reflect.deleteProperty(document, 'execCommand')
    }
  })
})
