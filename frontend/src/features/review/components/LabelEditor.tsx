import {
  useEffect,
  useEffectEvent,
  useRef,
  useState,
  type CSSProperties,
  type ReactNode,
  type PointerEvent as ReactPointerEvent,
} from 'react'
import { useTranslation } from 'react-i18next'
import type { Box, LabeledBox, Verification } from '../../../shared/api/client'
import { BDD_CATEGORIES, sameBox, toBdd } from '../model/review'
import { useMenu } from '../../../shared/ui/menu/useMenu'
import '../../../shared/ui/menu/Menu.css'
import { useMedia } from '../../../shared/ui/media/useMedia'
import { ZOOM_STEP, useZoom } from '../../../shared/ui/zoom/useZoom'
import { ZoomControls } from '../../../shared/ui/zoom/ZoomControls'

const MIN_SIZE = 4 // px in the image

type Status = 'kept' | 'lost' | 'unchecked' | 'edited'
type Tool = 'select' | 'draw'
type Corner = 0 | 1 | 2 | 3 // top-left, top-right, bottom-right, bottom-left
type Drag =
  | { kind: 'move'; index: number; from: [number, number]; box: Box }
  | { kind: 'resize'; index: number; corner: Corner; box: Box }
  | { kind: 'draw'; from: [number, number] }
  | { kind: 'pan'; from: [number, number]; start: { x: number; y: number } } // client px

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

// What the selected box is: a pill with the categories in the app's own menu.
function CategoryMenu({ value, onChange }: { value: string | null; onChange: (category: string) => void }) {
  const { t } = useTranslation()
  const menu = useMenu()
  const known = BDD_CATEGORIES.some((c) => c === value)
  return (
    // keys pressed in the open menu are the menu's, not the review's (K, D, Esc…)
    <span className="menu-box" ref={menu.box} onKeyDown={(e) => menu.open && e.stopPropagation()}>
      <button
        ref={menu.button}
        type="button"
        className="secondary category-button"
        aria-label={t('review.editor.categoryLabel', { category: value ?? t('review.editor.none') })}
        {...menu.buttonProps}
        onClick={menu.toggle}
      >
        {value ?? t('review.editor.noCategory')}
      </button>
      {menu.open && (
        <span {...menu.menuProps} aria-label={t('review.editor.category')}>
          {[...(value && !known ? [value] : []), ...BDD_CATEGORIES].map((c) => (
            <button
              key={c}
              type="button"
              role="menuitemradio"
              aria-checked={c === value}
              onClick={() => {
                menu.close()
                if (c !== value) onChange(c)
              }}
            >
              {c}
            </button>
          ))}
        </span>
      )}
    </span>
  )
}

// The wipe's line over the stage: before on its left, after on its right. Drag it, or the arrow keys.
function WipeLine({ at, onMove }: { at: number; onMove: (at: number) => void }) {
  const { t } = useTranslation()
  const clamp = (v: number) => Math.max(0, Math.min(1, v))
  return (
    <div
      className="wipe-line"
      style={{ left: `${at * 100}%` }}
      role="slider"
      tabIndex={0}
      aria-label={t('review.editor.wipe')}
      aria-valuemin={0}
      aria-valuemax={100}
      aria-valuenow={Math.round(at * 100)}
      onPointerDown={(e) => e.button === 0 && e.currentTarget.setPointerCapture?.(e.pointerId)}
      onPointerMove={(e) => {
        const stage = e.currentTarget.parentElement?.getBoundingClientRect()
        if (stage && e.currentTarget.hasPointerCapture?.(e.pointerId)) onMove(clamp((e.clientX - stage.left) / stage.width))
      }}
      onKeyDown={(e) => {
        const step = { ArrowLeft: -0.05, ArrowRight: 0.05 }[e.key]
        if (!step) return
        e.stopPropagation() // not the previous / next image
        onMove(clamp(at + step))
      }}
    >
      <span className="wipe-knob" aria-hidden="true">
        ‹ ›
      </span>
      <span className="wipe-side left" aria-hidden="true">
        {t('review.show.before')}
      </span>
      <span className="wipe-side right" aria-hidden="true">
        {t('review.show.after')}
      </span>
    </div>
  )
}

// The generated image with its labels as boxes you can select, move, resize, draw and delete.
// Labels equal to a starting label keep the check's colour (kept green, lost red); changed or
// new ones are orange. A lost label you moved or deleted stays as a red "lost here" ghost.
// New objects the detector found (dotted) become labels with one click.
// Scroll zooms around the pointer, dragging the image (or the middle button) moves it,
// double-click zooms in or back out; the original (`before`) is drawn in the same view,
// so Before / After / Flick compare the same spot.
export function LabelEditor({
  itemKey,
  toolbarEnd,
  src,
  alt,
  before,
  labels,
  start,
  verification,
  onChange,
  active,
}: {
  // the image under review; when it changes the editor starts over and crossfades from the old picture
  itemKey: string
  toolbarEnd?: ReactNode // shown at the right end of the tool bar (the review's Before / After switch)
  src: string
  alt: string
  // the original: `shown` draws it over the result, `tag` labels it; `wipe` draws it left of a line to drag
  // `labels`: the labels passed in with the photo, drawn on it instead of the check's boxes
  before?: { src: string | null; shown: boolean; tag?: boolean; wipe?: boolean; labels?: LabeledBox[] }
  labels: LabeledBox[]
  start: LabeledBox[]
  verification: Verification | null | undefined
  onChange: (labels: LabeledBox[]) => void
  active: boolean // handle the editing keys (B, V, H, Z, + - 0, Delete, Ctrl+Z, Esc)
}) {
  const { t } = useTranslation()
  const [size, setSize] = useState<{ w: number; h: number } | null>(null)
  const [tool, setTool] = useState<Tool>('select')
  const [selected, setSelected] = useState<number | null>(null)
  const [draft, setDraft] = useState<LabeledBox[] | null>(null) // while dragging
  const [drawing, setDrawing] = useState<Box | null>(null)
  const [history, setHistory] = useState<LabeledBox[][]>([])
  const [lastCategory, setLastCategory] = useState<string>('car')
  const drag = useRef<Drag | null>(null)
  const svg = useRef<SVGSVGElement>(null)
  const viewport = useRef<HTMLDivElement>(null)
  const zoom = useZoom(viewport, undefined, dropDrag)
  const finger = useMedia('(pointer: coarse)')
  const [panning, setPanning] = useState(false)
  const [hidden, setHidden] = useState(false) // labels hidden to see the picture under them

  // A new image: keep the editor (and its <img>, which shows the old picture until the new one
  // is decoded) instead of mounting a new one, start its state over, and fade the old picture
  // out at its old zoom while the boxes of the new one fade in.
  // the boxes of a new picture land one by one, the lost ones pulse; only once per picture
  const [landed, setLanded] = useState<string | null>(null)
  const hasSize = size !== null
  useEffect(() => {
    if (!hasSize) return
    const timer = setTimeout(() => setLanded(itemKey), 3200)
    return () => clearTimeout(timer)
  }, [itemKey, hasSize])

  // where the wipe's line is, 0..1 across the stage
  const [line, setLine] = useState(0.5)
  const wiping = !!before?.wipe && !before.shown && !!before.src

  const visibleSrc = before?.shown && before.src ? before.src : src
  const [shownItem, setShownItem] = useState({ key: itemKey, src: visibleSrc })
  const [leaving, setLeaving] = useState<{ n: number; src: string; transform: string } | null>(null)
  if (shownItem.key !== itemKey) {
    setShownItem({ key: itemKey, src: visibleSrc })
    setSelected(null)
    setDraft(null)
    setDrawing(null)
    setHistory([])
    setTool('select')
    const reduce = typeof matchMedia === 'function' && matchMedia('(prefers-reduced-motion: reduce)').matches
    setLeaving(
      reduce
        ? null
        : {
            n: (leaving?.n ?? 0) + 1,
            src: shownItem.src,
            transform: `translate(${zoom.view.x}px, ${zoom.view.y}px) scale(${zoom.view.s})`,
          },
    )
    zoom.reset()
  } else if (shownItem.src !== visibleSrc) {
    setShownItem({ key: itemKey, src: visibleSrc })
  }

  // the original is on show with the labels passed in: they are there to look at, not to edit
  const passedIn = before?.shown && before.src && before.labels?.length ? before.labels : null

  const shown = draft ?? labels
  const statuses = startStatuses(start, verification)
  const statusOf = (l: LabeledBox): Status => {
    const k = start.findIndex((s) => s.category === l.category && sameBox(s.box, l.box))
    return k < 0 ? 'edited' : statuses[k]
  }
  const ghosts = start.filter(
    (s, k) => statuses[k] === 'lost' && !labels.some((l) => sameBox(l.box, s.box) && l.category === s.category),
  )

  const counts = { kept: 0, lost: ghosts.length, unchecked: 0, edited: 0 }
  for (const l of shown) counts[statusOf(l)]++
  const invented = verification?.invented_objects?.length ?? 0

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
    if (selected === null || passedIn) return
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

  function focusSelected() {
    if (selected === null || !size) return
    zoom.focusBox(labels[selected].box, size)
  }

  const onKey = useEffectEvent((e: KeyboardEvent) => {
    const t = e.target as HTMLElement | null
    if (t && /^(INPUT|SELECT|TEXTAREA)$/.test(t.tagName)) return
    const plain = !e.ctrlKey && !e.metaKey && !e.altKey
    if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'z') {
      e.preventDefault()
      undo()
    } else if (e.key === 'Delete' || e.key === 'Backspace') {
      removeSelected()
    } else if (plain && e.key.toLowerCase() === 'b') {
      setTool('draw')
    } else if (plain && e.key.toLowerCase() === 'v') {
      setTool('select')
    } else if (plain && e.key.toLowerCase() === 'h') {
      setHidden((h) => !h)
    } else if (plain && e.key.toLowerCase() === 'z') {
      focusSelected()
    } else if (plain && (e.key === '+' || e.key === '=')) {
      zoom.zoomBy(ZOOM_STEP)
    } else if (plain && e.key === '-') {
      zoom.zoomBy(1 / ZOOM_STEP)
    } else if (plain && e.key === '0') {
      zoom.fit()
    } else if (e.key === 'Escape') {
      setSelected(null)
      blurBox()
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

  // a box clicked keeps the keyboard focus; drop it with the selection, or it keeps a focus ring
  function blurBox() {
    const el = document.activeElement
    if (el instanceof SVGElement && svg.current?.contains(el)) el.blur()
  }

  function onDown(e: ReactPointerEvent<SVGSVGElement>) {
    blurBox()
    // middle button always moves the view; the left one does on the picture, when zoomed in
    if (e.button === 1 || (e.button === 0 && tool === 'select' && zoom.zoomed)) {
      e.preventDefault()
      svg.current?.setPointerCapture?.(e.pointerId)
      drag.current = {
        kind: 'pan',
        from: [e.clientX, e.clientY],
        start: zoom.position(),
      }
      setPanning(true)
      if (e.button === 0) setSelected(null)
      return
    }
    if (e.button === 0 && tool === 'select') setSelected(null)
    if (tool !== 'draw' || e.button !== 0 || passedIn) return
    svg.current?.setPointerCapture?.(e.pointerId)
    drag.current = { kind: 'draw', from: point(e) }
    setSelected(null)
  }

  function startMove(e: ReactPointerEvent, index: number) {
    if (tool !== 'select' || e.button !== 0) return
    e.stopPropagation()
    // a finger on a box may only be scrolling the page: a tap picks the box, then it moves
    if (e.pointerType === 'touch' && !zoom.zoomed && selected !== index) return
    svg.current?.setPointerCapture?.(e.pointerId)
    setSelected(index)
    drag.current = {
      kind: 'move',
      index,
      from: point(e),
      box: labels[index].box,
    }
  }

  function startResize(e: ReactPointerEvent, index: number, corner: Corner) {
    e.stopPropagation()
    svg.current?.setPointerCapture?.(e.pointerId)
    drag.current = { kind: 'resize', index, corner, box: labels[index].box }
  }

  function onMove(e: ReactPointerEvent<SVGSVGElement>) {
    const d = drag.current
    if (!d || !size) return
    if (d.kind === 'pan') return zoom.panTo(d.start.x + e.clientX - d.from[0], d.start.y + e.clientY - d.from[1])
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

  // the drag stops where it began: the page took the finger to scroll, or a second one came to pinch
  function dropDrag() {
    drag.current = null
    setDraft(null)
    setDrawing(null)
    setPanning(false)
  }

  function onUp() {
    const d = drag.current
    drag.current = null
    if (d?.kind === 'pan') return setPanning(false)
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

  const rect = (b: Box) => ({
    x: b[0],
    y: b[1],
    width: b[2] - b[0],
    height: b[3] - b[1],
  })
  // handles keep their size on screen at any zoom
  const handle = Math.max(8, (size?.w ?? 1280) / (finger ? 26 : 80)) / zoom.view.s
  const tagSize = Math.max(16, (size?.w ?? 1280) / (finger ? 26 : 45)) / zoom.view.s // "+ Add" on a new object
  const sel = selected !== null && !passedIn ? shown[selected] : null

  return (
    <div className="label-editor">
      <div className="editor-bar">
        <div className="editor-tools" role="toolbar" aria-label={t('review.editor.toolbar')}>
          <button
            type="button"
            className="tool"
            aria-pressed={tool === 'select'}
            title={t('review.editor.selectTitle')}
            aria-label={t('review.editor.select')}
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
            title={t('review.editor.drawTitle')}
            aria-label={t('review.editor.draw')}
            onClick={() => setTool('draw')}
          >
            <svg
              width="20"
              height="20"
              viewBox="0 0 20 20"
              aria-hidden="true"
              fill="none"
              stroke="currentColor"
              strokeWidth="2"
            >
              <rect x="3" y="5" width="14" height="10" rx="1" strokeDasharray="3 2" />
              <path d="M10 8v4M8 10h4" />
            </svg>
          </button>
          <button
            type="button"
            className="tool"
            title={t('review.editor.deleteTitle')}
            aria-label={t('review.editor.delete')}
            disabled={selected === null}
            onClick={removeSelected}
          >
            <svg
              width="20"
              height="20"
              viewBox="0 0 20 20"
              aria-hidden="true"
              fill="none"
              stroke="currentColor"
              strokeWidth="2"
              strokeLinecap="round"
            >
              <path d="M4 6h12M8 6V4h4v2M6 6l1 10h6l1-10" />
            </svg>
          </button>
          <button
            type="button"
            className="tool"
            title={t('review.editor.undoTitle')}
            aria-label={t('review.editor.undo')}
            disabled={history.length === 0}
            onClick={undo}
          >
            <svg
              width="20"
              height="20"
              viewBox="0 0 20 20"
              aria-hidden="true"
              fill="none"
              stroke="currentColor"
              strokeWidth="2"
              strokeLinecap="round"
              strokeLinejoin="round"
            >
              <path d="M7 5L3 9l4 4" />
              <path d="M3 9h9a5 5 0 0 1 0 10h-2" />
            </svg>
          </button>
          <button
            type="button"
            className="tool"
            aria-pressed={hidden}
            title={hidden ? t('review.editor.showLabelsTitle') : t('review.editor.hideLabelsTitle')}
            aria-label={t('review.editor.hideLabels')}
            onClick={() => setHidden((h) => !h)}
          >
            <svg
              width="20"
              height="20"
              viewBox="0 0 20 20"
              aria-hidden="true"
              fill="none"
              stroke="currentColor"
              strokeWidth="2"
              strokeLinecap="round"
            >
              <path d="M2 10s3-5.5 8-5.5S18 10 18 10s-3 5.5-8 5.5S2 10 2 10z" />
              <circle cx="10" cy="10" r="2.5" />
              {hidden && <path d="M3 17L17 3" />}
            </svg>
          </button>
        </div>
        {toolbarEnd}
      </div>

      <figure className="editor-figure">
        <div
          ref={viewport}
          className={`editor-canvas${tool === 'draw' ? ' drawing' : ''}${zoom.zoomed ? ' zoomed' : ''}${panning ? ' panning' : ''}`}
        >
          <div
            className={`checked editor-zoom zoom-layer${zoom.view.smooth ? ' smooth' : ''}`}
            style={
              {
                transform: `translate(${zoom.view.x}px, ${zoom.view.y}px) scale(${zoom.view.s})`,
                // box lines and dashes keep their width on screen (non-scaling-stroke ignores CSS scale)
                '--zoom': zoom.view.s,
              } as CSSProperties
            }
          >
            <img
              src={src}
              alt={alt}
              onLoad={(e) =>
                setSize({
                  w: e.currentTarget.naturalWidth,
                  h: e.currentTarget.naturalHeight,
                })
              }
            />
            {before?.shown && before.src && <img className="before-layer" src={before.src} alt={t('review.editor.originalAlt')} />}
            {wiping && (
              <img
                className="before-layer"
                src={before!.src!}
                alt={t('review.editor.originalAlt')}
                // the line stays put on the stage while the layer zooms and moves under it
                style={{ clipPath: `inset(0 calc(100% - (${line * 100}% - ${zoom.view.x}px) / ${zoom.view.s}) 0 0)` }}
              />
            )}
            {size && (
              <svg
                key={itemKey} // the new image's boxes fade in
                ref={svg}
                className={`overlay editable${landed === itemKey ? '' : ' landing'}`}
                viewBox={`0 0 ${size.w} ${size.h}`}
                preserveAspectRatio="xMidYMid meet"
                onPointerDown={onDown}
                onPointerMove={onMove}
                onPointerUp={onUp}
                onPointerCancel={dropDrag}
                onDoubleClick={(e) => {
                  if (e.target !== svg.current || tool !== 'select') return
                  if (zoom.zoomed) zoom.fit()
                  else zoom.zoomBy(2.5, e)
                }}
              >
                {!hidden &&
                  passedIn?.map((l, k) => <rect key={`p${k}`} className="yours" {...rect(l.box)} />)}
                {!hidden && !passedIn && (
                  <>
                    {ghosts.map((g, k) => (
                      <rect key={`g${k}`} className="lost ghost" {...rect(g.box)}>
                        <title>{t('review.editor.lostHere', { category: g.category })}</title>
                      </rect>
                    ))}
                    {(verification?.invented_objects ?? []).map((d, k) => {
                      const r = rect(d.box)
                      return (
                        // "+ Add" shows over the box while it is pointed at or focused
                        <g key={`i${k}`} className="addable-box">
                          <rect
                            className="invented addable"
                            {...r}
                            role="button"
                            tabIndex={0}
                            aria-label={t('review.editor.addNew', { label: d.label })}
                            onPointerDown={(e) => e.stopPropagation()}
                            onClick={() => addDetected(d.box, d.label)}
                            onKeyDown={(e) => e.key === 'Enter' && addDetected(d.box, d.label)}
                          >
                            <title>{t('review.editor.newObject', { label: d.label })}</title>
                          </rect>
                          <text
                            className="add-tag"
                            x={r.x + r.width / 2}
                            y={r.y + r.height / 2}
                            fontSize={tagSize}
                            aria-hidden="true"
                          >
                            {t('review.editor.add')}
                          </text>
                        </g>
                      )
                    })}
                    {shown.map((l, k) => {
                      const status = statusOf(l)
                      return (
                        <rect
                          key={`l${k}`}
                          style={{ '--i': Math.min(k, 8) } as CSSProperties}
                          className={`${status}${selected === k ? ' selected' : ''}`}
                          {...rect(l.box)}
                          role="button"
                          tabIndex={0}
                          aria-label={t('review.editor.boxLabel', { category: l.category ?? t('review.editor.box'), status: t(`review.editor.status.${status}`) })}
                          aria-pressed={selected === k}
                          onPointerDown={(e) => startMove(e, k)}
                          onClick={() => setSelected(k)}
                          onKeyDown={(e) => e.key === 'Enter' && setSelected(k)}
                        >
                          <title>
                            {t('review.editor.boxTitle', { category: l.category ?? t('review.editor.box'), status: t(`review.editor.status.${status}`) })}
                          </title>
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
                  </>
                )}
                {drawing && <rect className="edited drawing-box" {...rect(drawing)} />}
              </svg>
            )}
          </div>
          {leaving && (
            <div
              key={leaving.n}
              className="editor-leaving"
              style={{ transform: leaving.transform }}
              onAnimationEnd={() => setLeaving(null)}
              aria-hidden="true"
            >
              <img src={leaving.src} alt="" />
            </div>
          )}
          {wiping && <WipeLine at={line} onMove={setLine} />}
          {before?.shown && before.tag && <span className="stage-tag">{t('review.show.before')}</span>}
          <ZoomControls zoom={zoom} />
        </div>
        {/* one spot under (or, on a computer, over the bottom left of) the image: the selected
            box's category while a box is selected, else the legend */}
        {passedIn ? (
          <figcaption className="legend editor-legend">
            <span className="yours">
              {t('review.editor.yours', { count: passedIn.length })}
            </span>
          </figcaption>
        ) : sel && selected !== null ? (
          <div className="selected-bar">
            <CategoryMenu value={sel.category ?? null} onChange={setCategory} />
            <button type="button" className="secondary" title={t('review.editor.zoomBoxTitle')} onClick={focusSelected}>
              {t('review.editor.zoomIn')} <kbd>Z</kbd>
            </button>
          </div>
        ) : (
          counts.kept + counts.lost + counts.unchecked + counts.edited + invented > 0 && (
            <figcaption className="legend editor-legend">
              {counts.kept > 0 && <span className="kept">{t('review.editor.kept', { n: counts.kept })}</span>}
              {counts.lost > 0 && <span className="lost">{t('review.editor.lost', { n: counts.lost })}</span>}
              {counts.unchecked > 0 && <span className="unchecked">{t('review.editor.notChecked', { n: counts.unchecked })}</span>}
              {invented > 0 && (
                <span className="invented" title={t('review.editor.newTitle')}>
                  {t('review.editor.new', { n: invented })}
                </span>
              )}
              {counts.edited > 0 && <span className="edited">{t('review.editor.editedCount', { n: counts.edited })}</span>}
            </figcaption>
          )
        )}
      </figure>
    </div>
  )
}
