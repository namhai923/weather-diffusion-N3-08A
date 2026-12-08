import { matchStatus, type PasteKind } from '../../lib/labels'
import type { LabelsState } from './useLabels'
import './LabelsInput.css'

// The words of the labels input per view: one photo (pasted boxes) or a batch (pasted BDD JSON).
const TEXT: Record<PasteKind, { fileLabel: string; pasteSummary: string; pasteLabel: string; pasteHelp: string; placeholder: string }> = {
  boxes: {
    fileLabel: 'Labels file for this photo',
    pasteSummary: 'Paste boxes instead',
    pasteLabel: 'Boxes',
    pasteHelp: 'JSON in photo pixels; add a category to check it. Pasted boxes win over the file.',
    placeholder: '[[x1, y1, x2, y2], {"box": [x1, y1, x2, y2], "category": "car"}]',
  },
  bdd: {
    fileLabel: 'Labels file',
    pasteSummary: 'Paste labels JSON instead',
    pasteLabel: 'Labels JSON',
    pasteHelp: 'BDD100K format, matched by file name. Pasted labels win over the file.',
    placeholder: '[{"name": "a.jpg", "labels": [{"category": "car", "box2d": {"x1": 0, "y1": 0, "x2": 10, "y2": 10}}]}]',
  },
}

// The labels part of the photo cards (single and batch): a BDD100K labels file, or the JSON
// pasted instead (labels.ts decides which wins and what goes with each photo).
export function LabelsInput({ state, photos }: { state: LabelsState; photos: File[] }) {
  const text = TEXT[state.kind]
  const status = matchStatus(state.kind, state.labels, photos)
  return (
    <div className="labels-input">
      <div className="file-row">
        <label className="secondary">
          Labels file
          <input
            className="visually-hidden"
            type="file"
            accept=".json,application/json"
            aria-label={text.fileLabel}
            onChange={(e) => void state.setFile(e.target.files?.[0] ?? null)}
          />
        </label>
        <span>
          {state.fileName ? <b>{state.fileName}</b> : <span className="placeholder">optional, BDD100K .json</span>}
          {status && <small> · {status}</small>}
        </span>
      </div>
      <details className="more compact">
        <summary>{text.pasteSummary}</summary>
        <label className="field">
          <span>{text.pasteHelp}</span>
          <textarea
            aria-label={text.pasteLabel}
            rows={3}
            placeholder={text.placeholder}
            value={state.text}
            onChange={(e) => state.setText(e.target.value)}
          />
        </label>
      </details>
      {state.labels.error && (
        <p role="alert" className="error">
          {state.labels.error}
        </p>
      )}
    </div>
  )
}
