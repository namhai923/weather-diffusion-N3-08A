import { useId, useRef, useState, type ReactNode } from 'react'
import { useTranslation } from 'react-i18next'
import { matchStatus } from '../../lib/labels'
import { HoverTip, InfoIcon } from '../tip/HoverTip'
import { LabelsEditor, type LabelLink } from './LabelsEditor'
import type { LabelsState } from './useLabels'
import './LabelsInput.css'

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
  const { t } = useTranslation()
  // the words of the labels box per view: one photo (boxes) or a batch (matched by file name)
  const text = {
    fileLabel: t(`labels.input.${state.kind}.fileLabel`),
    about: t(`labels.input.${state.kind}.about`),
    example: t(`labels.input.${state.kind}.example`),
  }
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
    ? t('labels.input.waits', { file: state.fileName })
    : missing
      ? t('labels.input.notIn', { file: state.fileName ?? t('labels.input.theseLabels') })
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
              {t('labels.input.button')} <small>{found.length}</small>
            </>
          ) : (
            <>
              <span aria-hidden="true">+ </span>
              {t('labels.input.button')}
            </>
          )}
        </button>
        <HoverTip id={`labels-about-${state.kind}`} className="labels-about" label={<InfoIcon label={t('labels.input.about')} />}>
          <dl>
            <dt>{t('labels.input.with')}</dt> <dd>{text.about}</dd>
            <dt>{t('labels.input.without')}</dt> <dd>{t('labels.input.foundForYou')}</dd>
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
              <p className="labels-status">{note ?? t('labels.input.none')}</p>
            )}
            {state.text !== '' && (
              <>
                <button type="button" className="secondary" onClick={chooseFile}>
                  {t('labels.input.importFile')}
                </button>
                <button type="button" className="secondary" onClick={state.clear}>
                  {t('labels.input.clear')}
                </button>
              </>
            )}
            <button type="button" className="secondary" onClick={close}>
              {t('labels.input.done')}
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
