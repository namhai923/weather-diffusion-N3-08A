// The labels box's state for a view, over the labels module (shared/lib/labels).
import { useMemo, useState } from 'react'
import { useTranslation } from 'react-i18next'
import { EMPTY_DRAFT, fillLabels, importLabels, resolveLabels, type LabelsDraft, type PasteKind } from '../../lib/labels'
import type { Toasts } from '../toast/toasts'

// One text of labels per view; importing a file fills it in with the labels of `photoNames`.
export function useLabels(kind: PasteKind, photoNames: string[] = [], toasts?: Toasts) {
  const { t, i18n } = useTranslation()
  const [draft, setDraft] = useState(EMPTY_DRAFT)
  // photos came in (or the photo changed): their labels from the imported file go in the text
  const now = fillLabels(kind, draft, photoNames)
  if (now !== draft) setDraft(now)
  const language = i18n.language
  const labels = useMemo(() => {
    void language // the error to show is written in the page's language
    return resolveLabels(kind, now)
  }, [kind, now, language])

  // what was in the box can be brought back: the browser's own undo does not reach it
  function replace(next: LabelsDraft, title: string, body?: string) {
    setDraft(next)
    if (now.text.trim()) toasts?.show({ tone: 'info', title, body, action: { label: t('toast.undo'), run: () => setDraft(now) } })
  }

  async function setFile(f: File | null) {
    if (!f) return
    try {
      replace(importLabels(kind, f.name, await f.text()), t('labels.toast.replaced'), f.name)
    } catch (e) {
      setDraft({ ...EMPTY_DRAFT, error: `${f.name}: ${e instanceof Error ? e.message : String(e)}` })
    }
  }

  return {
    kind,
    fileName: now.file?.name ?? null,
    setFile,
    text: now.text,
    setText: (text: string) => setDraft((d) => ({ ...d, text, error: null })),
    clear: () => replace(EMPTY_DRAFT, t('labels.toast.cleared')),
    labels,
  }
}
export type LabelsState = ReturnType<typeof useLabels>
