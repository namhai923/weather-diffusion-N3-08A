import { useId, useRef, useState, type ReactNode } from 'react'
import { matchStatus, type PasteKind } from '../../lib/labels'
import { HoverTip, InfoIcon } from '../tip/HoverTip'
import { LabelsEditor, type LabelLink } from './LabelsEditor'
import type { LabelsState } from './useLabels'
import './LabelsInput.css'

// The words of the labels box per view: one photo (boxes) or a batch (matched by file name).
const TEXT: Record<PasteKind, { fileLabel: string; about: string; example: string }> = {
  boxes: {
    fileLabel: 'Labels file for this photo',
    about: 'a BDD100K .json, or boxes in photo pixels',
    example: '[{"category": "car", "box": [x1, y1, x2, y2]}]',
  },
  bdd: {
    fileLabel: 'Labels file',
    about: 'BDD100K .json, matched by file name',
    example: '[{"name": "a.jpg", "labels": [{"category": "car", "box": [x1, y1, x2, y2]}]}]',
  },
}

// The labels part of the photo cards (single and batch): the "+ Labels" button opens one text box
// to paste labels in, import a file into, and edit. `lead` goes first on the same row (the photo's
// time); `link` ties the text's lines to the boxes on the photo (single).
export function LabelsInput({
  state,
  photos,
  lead,
  link,
}: {
  state: LabelsState
  photos: File[]
  lead?: ReactNode
  link?: LabelLink
}) {
  const text = TEXT[state.kind]
  const id = useId()
  const fileInput = useRef<HTMLInputElement>(null)
  const button = useRef<HTMLButtonElement>(null)
  const [open, setOpen] = useState(false)
  const { error, errorLine } = state.labels
  const single = state.kind === 'boxes'
  // single: how many labels the photo has goes on the button; batch says how many photos matched
  const status = matchStatus(state.kind, state.labels, photos)
  const found = single && photos[0] ? state.labels.forPhoto(photos[0].name) : undefined
  const missing = single && status !== null && !found
  const waits = photos.length === 0 && state.fileName !== null
  const note = waits
    ? `${state.fileName}: waits for a photo`
    : missing
      ? `This photo is not in ${state.fileName ?? 'these labels'}`
      : status

  const chooseFile = () => fileInput.current?.click()
  const close = () => {
    setOpen(false)
    button.current?.focus()
  }

  return (
    <div className="labels-input">
      <div className="file-row">
        {lead}
        <input
          ref={fileInput}
          className="visually-hidden"
          type="file"
          accept=".json,application/json"
          aria-label={text.fileLabel}
          tabIndex={-1}
          onChange={(e) => {
            void state.setFile(e.target.files?.[0] ?? null)
            e.target.value = '' // the same file can be chosen again
          }}
        />
        <button
          ref={button}
          type="button"
          className="secondary labels-button"
          aria-expanded={open}
          aria-controls={open ? `${id}-box` : undefined}
          onClick={() => setOpen(!open)}
        >
          {found?.length ? (
            <>
              Labels <small>{found.length}</small>
            </>
          ) : (
            <>
              <span aria-hidden="true">+ </span>Labels
            </>
          )}
        </button>
        <HoverTip id={`labels-about-${state.kind}`} className="labels-about" label={<InfoIcon label="About labels" />}>
          <dl>
            <dt>With</dt> <dd>{text.about}</dd>
            <dt>Without</dt> <dd>objects are found for you</dd>
          </dl>
        </HoverTip>
        {!open && note && (!single || missing || waits) && <small className="labels-status">{note}</small>}
      </div>
      {open && (
        <div className="labels-box" id={`${id}-box`}>
          <LabelsEditor
            text={state.text}
            onText={state.setText}
            errorLine={errorLine}
            example={text.example}
            onImport={chooseFile}
            onClose={close}
            link={link}
          />
          <div className="labels-foot">
            {error ? (
              <p role="alert" className="error">
                {error}
              </p>
            ) : (
              <p className="labels-status">{note ?? 'No labels: objects are found for you'}</p>
            )}
            {state.text !== '' && (
              <>
                <button type="button" className="secondary" onClick={chooseFile}>
                  Import file
                </button>
                <button type="button" className="secondary" onClick={state.clear}>
                  Clear
                </button>
              </>
            )}
            <button type="button" className="secondary" onClick={close}>
              Done
            </button>
          </div>
        </div>
      )}
      {!open && error && (
        <p role="alert" className="error">
          {error}
        </p>
      )}
    </div>
  )
}
