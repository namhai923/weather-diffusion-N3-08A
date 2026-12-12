import { useEffect, useMemo, useRef, type ReactNode } from 'react'
import { useTranslation } from 'react-i18next'
import { entryLines, isBddLabels } from '../../lib/labels'
import { Mascot } from '../mascot/Mascot'

const LINE = 22 // px, the line height in LabelsInput.css
const PLAIN_OVER = 1500 // lines: a longer text is shown without colours, to keep typing quick

// The label pointed at, on the photo or in the text: the other one lights up too.
export type LabelLink = { index: number | null; onIndex: (index: number | null) => void }

// One line with its colours: the category as a chip, the keys and punctuation faded. The letters
// stay as they are: the textarea over it has the same ones in the same places.
const TOKEN = /("(?:[^"\\]|\\.)*")(\s*:)?|-?\d[\d.eE+-]*|[[\]{},]/g
function paint(line: string): ReactNode[] {
  const parts: ReactNode[] = []
  let at = 0
  let category = false // the next string is a category's name
  for (const m of line.matchAll(TOKEN)) {
    const [all, string, colon] = m
    parts.push(line.slice(at, m.index))
    at = m.index + all.length
    if (string && !colon && category) parts.push('"', <b key={at}>{string.slice(1, -1)}</b>, '"')
    else if (colon || /^[[\]{},]/.test(all)) parts.push(<i key={at}>{all}</i>)
    else parts.push(all)
    category = !!colon && string === '"category"'
  }
  parts.push(line.slice(at))
  return parts
}

// The labels as text: a textarea over the same text in colours, line numbers beside it. Empty, it
// looks like the app's drop zones; a line that is wrong turns red.
export function LabelsEditor({
  text,
  onText,
  errorLine,
  example,
  onImport,
  onClose,
  link,
}: {
  text: string
  onText: (text: string) => void
  errorLine: number | null
  example: string
  onImport: () => void
  onClose: () => void
  link?: LabelLink
}) {
  const { t } = useTranslation()
  const scroller = useRef<HTMLDivElement>(null)
  const lines = useMemo(() => text.split('\n'), [text])
  const plain = lines.length > PLAIN_OVER
  const painted = useMemo(() => (plain ? null : lines.map(paint)), [lines, plain])
  const linked = !!link
  const entries = useMemo(
    () => (linked && errorLine === null && !isBddLabels(text) ? entryLines(text) : []),
    [linked, errorLine, text],
  )
  const lit = link && link.index !== null ? entries[link.index] : undefined

  // a box pointed at on the photo: its line comes into view (the page stays put)
  const litLine = lit?.[0]
  useEffect(() => {
    const el = scroller.current
    if (!el || litLine === undefined) return
    const y = litLine * LINE
    if (y < el.scrollTop || y > el.scrollTop + el.clientHeight - 2 * LINE) el.scrollTop = Math.max(0, y - 2 * LINE)
  }, [litLine])

  // the line the caret is on lights its box
  function onCaret(at: number) {
    if (!link) return
    const line = text.slice(0, at).split('\n').length - 1
    const k = entries.findIndex(([first, last]) => first <= line && line <= last)
    link.onIndex(k < 0 ? null : k)
  }

  return (
    <div className={`labels-editor${text ? '' : ' is-empty'}`}>
      <div className="labels-scroll" ref={scroller}>
        {text && (
          <pre className="labels-lines" aria-hidden="true">
            {lines.map((_, k) => k + 1).join('\n')}
          </pre>
        )}
        <div className="labels-text">
          <pre aria-hidden="true">
            {painted
              ? painted.map((line, k) => (
                  <span
                    key={k}
                    className={k + 1 === errorLine ? 'bad' : lit && lit[0] <= k && k <= lit[1] ? 'lit' : undefined}
                  >
                    {line}
                  </span>
                ))
              : text}
          </pre>
          {/* it opens only when asked for, so it takes the focus then */}
          <textarea
            autoFocus
            aria-label={t('labels.editor.box')}
            aria-invalid={errorLine !== null || undefined}
            placeholder={example}
            spellCheck={false}
            autoComplete="off"
            data-gramm="false"
            data-gramm_editor="false"
            wrap="off"
            className={painted ? undefined : 'plain'}
            value={text}
            onChange={(e) => onText(e.target.value)}
            onSelect={(e) => onCaret(e.currentTarget.selectionStart)}
            onBlur={() => link?.onIndex(null)}
            onKeyDown={(e) => {
              if (e.key !== 'Escape') return
              e.stopPropagation()
              onClose()
            }}
          />
        </div>
      </div>
      {!text && (
        <div className="labels-empty">
          <Mascot size={66} labeled />
          <b>{t('labels.editor.paste')}</b>
          <span>{t('labels.editor.or')}</span>
          <button type="button" className="secondary" onClick={onImport}>
            {t('labels.editor.importAFile')}
          </button>
        </div>
      )}
    </div>
  )
}
