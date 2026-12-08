import { useEffect, useEffectEvent, useRef, useState, type PointerEvent as ReactPointerEvent } from 'react'
import type { Box, LabeledBox, Verification } from '../../../shared/api/client'
import { BDD_CATEGORIES, sameBox, toBdd } from '../model/review'

const MIN_SIZE = 4 // px in the image

type Status = 'kept' | 'lost' | 'unchecked' | 'edited'
type Tool = 'select' | 'draw'
type Corner = 0 | 1 | 2 | 3 // top-left, top-right, bottom-right, bottom-left
type Drag =
  | { kind: 'move'; index: number; from: [number, number]; box: Box }
  | { kind: 'resize'; index: number; corner: Corner; box: Box }
  | { kind: 'draw'; from: [number, number] }

// Check status of each starting label: kept / lost by the check, or not checkable.
function startStatuses(start: LabeledBox[], verification: Verification | null | undefined): Status[] {
  const objects = verification?.objects ?? []
  return start.map((_, k) => {
    const o = verification?.label_source === 'detector' ? objects[k] : objects.find((x) => x.index === k)
    return o ? (o.kept ? 'kept' : 'lost') : 'unchecked'
  })
}

const norm = (a: [number, number], b: [number, number]): Box => [
  Math.min(a[0], b[0]),
  Math.min(a[1], b[1]),
  Math.max(a[0], b[0]),
  Math.max(a[1], b[1]),
]

// The generated image with its labels as boxes you can select, move, resize, draw and delete.
// Labels equal to a starting label keep the check's colour (kept green, lost red); changed or
// new ones are orange. A lost label you moved or deleted stays as a red "lost here" ghost.
// New objects the detector found (dotted) become labels with one click.
export function LabelEditor({
  src,
  alt,
  labels,
  start,
  verification,
  onChange,
  active,
}: {
  src: string
  alt: string
  labels: LabeledBox[]
  start: LabeledBox[]
  verification: Verification | null | undefined
  onChange: (labels: LabeledBox[]) => void
  active: boolean // handle the editing keys (B, V, Delete, Ctrl+Z)
}) {
  const [size, setSize] = useState<{ w: number; h: number } | null>(null)
  const [tool, setTool] = useState<Tool>('select')
  const [selected, setSelected] = useState<number | null>(null)
  const [draft, setDraft] = useState<LabeledBox[] | null>(null) // while dragging
  const [drawing, setDrawing] = useState<Box | null>(null)
  const [history, setHistory] = useState<LabeledBox[][]>([])
  const [lastCategory, setLastCategory] = useState<string>('car')
  const drag = useRef<Drag | null>(null)
  const svg = useRef<SVGSVGElement>(null)

  const shown = draft ?? labels
  const statuses = startStatuses(start, verification)
  const statusOf = (l: LabeledBox): Status => {
    const k = start.findIndex((s) => s.category === l.category && sameBox(s.box, l.box))
    return k < 0 ? 'edited' : statuses[k]
  }
  const ghosts = start.filter(
    (s, k) => statuses[k] === 'lost' && !labels.some((l) => sameBox(l.box, s.box) && l.category === s.category),
  )

  function commit(next: LabeledBox[]) {
    setHistory((h) => [...h.slice(-49), labels])
    onChange(next)
  }

  function undo() {
    const prev = history.at(-1)
    if (!prev) return
    setHistory((h) => h.slice(0, -1))
    setSelected(null)
    onChange(prev)
  }

  function removeSelected() {
    if (selected === null) return
    commit(labels.filter((_, k) => k !== selected))
    setSelected(null)
  }

  function setCategory(category: string) {
    if (selected === null) return
    setLastCategory(category)
    commit(labels.map((l, k) => (k === selected ? { ...l, category } : l)))
  }

  function addDetected(box: Box, label: string) {
    if (labels.some((l) => sameBox(l.box, box))) return
    commit([...labels, { box, category: toBdd(label) }])
    setSelected(labels.length)
  }

  const onKey = useEffectEvent((e: KeyboardEvent) => {
    const t = e.target as HTMLElement | null
    if (t && /^(INPUT|SELECT|TEXTAREA)$/.test(t.tagName)) return
    if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'z') {
      e.preventDefault()
      undo()
    } else if (e.key === 'Delete' || e.key === 'Backspace') {
      removeSelected()
    } else if (!e.ctrlKey && !e.metaKey && !e.altKey && e.key.toLowerCase() === 'b') {
      setTool('draw')
    } else if (!e.ctrlKey && !e.metaKey && !e.altKey && e.key.toLowerCase() === 'v') {
      setTool('select')
    }
  })
  useEffect(() => {
    if (!active) return
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [active])

  // pointer position in image pixels, clamped to the image
  function point(e: ReactPointerEvent): [number, number] {
    const el = svg.current
    const ctm = el?.getScreenCTM?.()
    if (!el || !ctm || !size) return [0, 0]
    const p = new DOMPoint(e.clientX, e.clientY).matrixTransform(ctm.inverse())
    return [Math.max(0, Math.min(size.w, p.x)), Math.max(0, Math.min(size.h, p.y))]
  }

  function onDown(e: ReactPointerEvent<SVGSVGElement>) {
    if (tool !== 'draw' || e.button !== 0) return
    svg.current?.setPointerCapture?.(e.pointerId)
    drag.current = { kind: 'draw', from: point(e) }
    setSelected(null)
  }

  function startMove(e: ReactPointerEvent, index: number) {
    if (tool !== 'select' || e.button !== 0) return
    e.stopPropagation()
    svg.current?.setPointerCapture?.(e.pointerId)
    setSelected(index)
    drag.current = { kind: 'move', index, from: point(e), box: labels[index].box }
  }

  function startResize(e: ReactPointerEvent, index: number, corner: Corner) {
    e.stopPropagation()
    svg.current?.setPointerCapture?.(e.pointerId)
    drag.current = { kind: 'resize', index, corner, box: labels[index].box }
  }

  function onMove(e: ReactPointerEvent<SVGSVGElement>) {
    const d = drag.current
    if (!d || !size) return
    const p = point(e)
    if (d.kind === 'draw') return setDrawing(norm(d.from, p))
    let box: Box
    if (d.kind === 'move') {
      const [x1, y1, x2, y2] = d.box
      const dx = Math.max(-x1, Math.min(size.w - x2, p[0] - d.from[0]))
      const dy = Math.max(-y1, Math.min(size.h - y2, p[1] - d.from[1]))
      box = [x1 + dx, y1 + dy, x2 + dx, y2 + dy]
    } else {
      const [x1, y1, x2, y2] = d.box
      const fixed: [number, number] = [d.corner === 0 || d.corner === 3 ? x2 : x1, d.corner < 2 ? y2 : y1]
      box = norm(fixed, p)
    }
    setDraft(labels.map((l, k) => (k === d.index ? { ...l, box } : l)))
  }

  function onUp() {
    const d = drag.current
    drag.current = null
    if (d?.kind === 'draw') {
      const b = drawing
      setDrawing(null)
      if (b && b[2] - b[0] >= MIN_SIZE && b[3] - b[1] >= MIN_SIZE) {
        commit([...labels, { box: b, category: lastCategory }])
        setSelected(labels.length)
        setTool('select')
      }
      return
    }
    if (draft && d) {
      const b = draft[d.index].box
      if (b[2] - b[0] >= MIN_SIZE && b[3] - b[1] >= MIN_SIZE && !sameBox(b, labels[d.index].box)) commit(draft)
    }
    setDraft(null)
  }

  const rect = (b: Box) => ({ x: b[0], y: b[1], width: b[2] - b[0], height: b[3] - b[1] })
  const handle = Math.max(8, (size?.w ?? 1280) / 80)
  const sel = selected !== null ? shown[selected] : null

  return (
    <div className="label-editor">
      <div className="editor-tools" role="toolbar" aria-label="Edit labels">
        <button
          type="button"
          className="tool"
          aria-pressed={tool === 'select'}
          title="Select and move (V)"
          aria-label="Select and move"
          onClick={() => setTool('select')}
        >
          <svg width="20" height="20" viewBox="0 0 20 20" aria-hidden="true" fill="currentColor">
            <path d="M5 3l10 6-4.5 1 2.5 5-2 1-2.5-5L5 14z" />
          </svg>
        </button>
        <button
          type="button"
          className="tool"
          aria-pressed={tool === 'draw'}
          title="Draw a box (B)"
          aria-label="Draw a box"
          onClick={() => setTool('draw')}
        >
          <svg width="20" height="20" viewBox="0 0 20 20" aria-hidden="true" fill="none" stroke="currentColor" strokeWidth="2">
            <rect x="3" y="5" width="14" height="10" rx="1" strokeDasharray="3 2" />
            <path d="M10 8v4M8 10h4" />
          </svg>
        </button>
        <button
          type="button"
          className="tool"
          title="Delete box (Del)"
          aria-label="Delete box"
          disabled={selected === null}
          onClick={removeSelected}
        >
          <svg width="20" height="20" viewBox="0 0 20 20" aria-hidden="true" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round">
            <path d="M4 6h12M8 6V4h4v2M6 6l1 10h6l1-10" />
          </svg>
        </button>
        <button
          type="button"
          className="tool"
          title="Undo (Ctrl+Z)"
          aria-label="Undo"
          disabled={history.length === 0}
          onClick={undo}
        >
          <svg width="20" height="20" viewBox="0 0 20 20" aria-hidden="true" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
            <path d="M7 5L3 9l4 4" />
            <path d="M3 9h9a5 5 0 0 1 0 10h-2" />
          </svg>
        </button>
      </div>

      <figure className="editor-figure">
        <div className={`checked editor-canvas${tool === 'draw' ? ' drawing' : ''}`}>
          <img src={src} alt={alt} onLoad={(e) => setSize({ w: e.currentTarget.naturalWidth, h: e.currentTarget.naturalHeight })} />
          {size && (
            <svg
              ref={svg}
              className="overlay editable"
              viewBox={`0 0 ${size.w} ${size.h}`}
              preserveAspectRatio="xMidYMid meet"
              onPointerDown={onDown}
              onPointerMove={onMove}
              onPointerUp={onUp}
              onPointerCancel={onUp}
            >
              {ghosts.map((g, k) => (
                <rect key={`g${k}`} className="lost ghost" {...rect(g.box)}>
                  <title>{`${g.category}: lost here`}</title>
                </rect>
              ))}
              {(verification?.invented_objects ?? []).map((d, k) => (
                <rect
                  key={`i${k}`}
                  className="invented addable"
                  {...rect(d.box)}
                  role="button"
                  tabIndex={0}
                  aria-label={`Add the new ${d.label} as a label`}
                  onPointerDown={(e) => e.stopPropagation()}
                  onClick={() => addDetected(d.box, d.label)}
                  onKeyDown={(e) => e.key === 'Enter' && addDetected(d.box, d.label)}
                >
                  <title>{`new ${d.label}: click to add as a label`}</title>
                </rect>
              ))}
              {shown.map((l, k) => {
                const status = statusOf(l)
                return (
                  <rect
                    key={`l${k}`}
                    className={`${status}${selected === k ? ' selected' : ''}`}
                    {...rect(l.box)}
                    role="button"
                    tabIndex={0}
                    aria-label={`${l.category ?? 'box'}, ${status}`}
                    aria-pressed={selected === k}
                    onPointerDown={(e) => startMove(e, k)}
                    onClick={() => setSelected(k)}
                    onKeyDown={(e) => e.key === 'Enter' && setSelected(k)}
                  >
                    <title>{`${l.category ?? 'box'} (${status})`}</title>
                  </rect>
                )
              })}
              {sel &&
                ([0, 1, 2, 3] as Corner[]).map((c) => (
                  <rect
                    key={`h${c}`}
                    className="handle"
                    x={(c === 0 || c === 3 ? sel.box[0] : sel.box[2]) - handle / 2}
                    y={(c < 2 ? sel.box[1] : sel.box[3]) - handle / 2}
                    width={handle}
                    height={handle}
                    onPointerDown={(e) => startResize(e, selected!, c)}
                  />
                ))}
              {drawing && <rect className="edited drawing-box" {...rect(drawing)} />}
            </svg>
          )}
        </div>
        <figcaption className="legend editor-legend">
          <span className="kept">kept</span>
          <span className="lost">lost</span>
          <span className="invented">new, no label (click to add)</span>
          <span className="edited">your edit</span>
        </figcaption>
        {sel && selected !== null && (
          <div className="selected-bar">
            <label>
              <span>Box {selected + 1}</span>
              <select aria-label="Category" value={sel.category ?? ''} onChange={(e) => setCategory(e.target.value)}>
                {!BDD_CATEGORIES.includes(sel.category as (typeof BDD_CATEGORIES)[number]) && (
                  <option value={sel.category ?? ''}>{sel.category ?? 'no category'}</option>
                )}
                {BDD_CATEGORIES.map((c) => (
                  <option key={c} value={c}>
                    {c}
                  </option>
                ))}
              </select>
            </label>
          </div>
        )}
      </figure>
    </div>
  )
}
