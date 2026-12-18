import { Bookmark, Trash2 } from 'lucide-react'
import { useState } from 'react'
import { useTranslation } from 'react-i18next'
import { BaseSelect, Button, Input, toast } from '@/components/ui'
import { useDeleteView, useSaveView, useSavedViews } from '@/hooks/queries'
import { ApiError } from '@/lib/api'

/**
 * Saved views: name a page's filters and recall them.
 *
 * Per user. Saving under the same name updates the view rather than creating
 * a second copy.
 */
export function SavedViewsControl({
  page,
  current,
  onApply,
}: {
  page: string
  current: Record<string, unknown>
  onApply: (params: Record<string, unknown>) => void
}) {
  const { t } = useTranslation()
  const { data: views = [] } = useSavedViews(page)
  const save = useSaveView(page)
  const remove = useDeleteView(page)
  const [active, setActive] = useState('')
  const [naming, setNaming] = useState(false)
  const [name, setName] = useState('')

  function submit() {
    const trimmed = name.trim()
    if (!trimmed) return
    save.mutate(
      { name: trimmed, params: current },
      {
        onSuccess: (view) => {
          setActive(view.id)
          setNaming(false)
          setName('')
          toast('ok', t('views.saved'))
        },
        onError: (error) =>
          toast('danger', t('views.saveFailed'), error instanceof ApiError ? error.message : ''),
      },
    )
  }

  return (
    <div className="flex items-center gap-1.5">
      <BaseSelect
        value={active}
        aria-label={t('views.title')}
        className="h-9 w-44"
        onChange={(event) => {
          const id = event.target.value
          setActive(id)
          const view = views.find((item) => item.id === id)
          if (view) onApply(view.params_json)
        }}
      >
        <option value="">{t('views.title')}</option>
        {views.map((view) => (
          <option key={view.id} value={view.id}>
            {view.name}
          </option>
        ))}
      </BaseSelect>
      {active && (
        <Button
          size="sm"
          variant="ghost"
          aria-label={t('views.delete')}
          onClick={() =>
            remove.mutate(active, {
              onSuccess: () => setActive(''),
              // A rejection used to be silent: the view stayed in the list and no reason was shown.
              onError: (error) =>
                toast(
                  'danger',
                  t('views.deleteFailed'),
                  error instanceof ApiError ? error.message : '',
                ),
            })
          }
        >
          <Trash2 className="h-3.5 w-3.5" />
        </Button>
      )}
      {naming ? (
        <form
          className="flex items-center gap-1"
          onSubmit={(event) => {
            event.preventDefault()
            submit()
          }}
        >
          <Input
            autoFocus
            value={name}
            maxLength={80}
            placeholder={t('views.namePlaceholder')}
            aria-label={t('views.name')}
            className="h-9 w-40"
            onChange={(event) => setName(event.target.value)}
          />
          <Button size="sm" type="submit" variant="secondary" loading={save.isPending}>
            {t('app.save')}
          </Button>
        </form>
      ) : (
        <Button size="sm" variant="ghost" onClick={() => setNaming(true)}>
          <Bookmark className="h-3.5 w-3.5" />
          {t('views.save')}
        </Button>
      )}
    </div>
  )
}
