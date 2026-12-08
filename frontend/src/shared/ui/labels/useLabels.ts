// The labels input's state for a view, over the labels module (shared/lib/labels).
import { useMemo, useState } from 'react'
import { parseBddLabels, resolveLabels, type LabelsFile, type PasteKind } from '../../lib/labels'

// The labels input's state for a view: the file, the pasted text and what they resolve to.
export function useLabels(kind: PasteKind) {
  const [file, setFileState] = useState<LabelsFile | null>(null)
  const [fileError, setFileError] = useState<string | null>(null)
  const [text, setText] = useState('')
  const labels = useMemo(() => resolveLabels(kind, file, text, fileError), [kind, file, text, fileError])

  async function setFile(f: File | null) {
    setFileError(null)
    if (!f) return setFileState(null)
    try {
      setFileState({ name: f.name, byImage: parseBddLabels(await f.text()) })
    } catch (e) {
      setFileState(null)
      setFileError(`${f.name}: ${e instanceof Error ? e.message : String(e)}`)
    }
  }

  return { kind, fileName: file?.name ?? null, setFile, text, setText, labels }
}
export type LabelsState = ReturnType<typeof useLabels>
