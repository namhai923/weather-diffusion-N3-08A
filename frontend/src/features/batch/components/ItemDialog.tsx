import { useEffect, useEffectEvent, useRef, useState, type CSSProperties, type PointerEvent, type ReactNode, type RefObject } from 'react'
import { useTranslation } from 'react-i18next'
import { stepSummary } from '../../../shared/api/run'
import { stem } from '../../../shared/lib/export'
import { ArrowButton } from '../../../shared/ui/arrow/ArrowButton'
import { Dialog } from '../../../shared/ui/dialog/Dialog'
import { DownloadLink } from '../../../shared/ui/download/DownloadLink'
import { CheckedImage, CheckLine, DecisionBadge } from '../../../shared/ui/labels/LabelCheck'
import { prefersMotion } from '../../../shared/ui/motion/prefersMotion'
import { HowItWasMade } from '../../../shared/ui/steps/StepGrid'
import { useZoom, ZOOM_STEP, type Zoom } from '../../../shared/ui/zoom/useZoom'
import { ZoomControls } from '../../../shared/ui/zoom/ZoomControls'
import { itemName, type BatchItem } from '../model/batch'

const transformOf = ({ view }: Zoom) => `translate(${view.x}px, ${view.y}px) scale(${view.s})`

const pictureOf = (item: BatchItem) => (item.result ? `data:image/jpeg;base64,${item.result.image}` : null)

// Done once the picture can be drawn at once (or cannot be loaded).
async function decoded(src: string | null) {
  if (!src) return
  const img = new Image()
  img.src = src
  await img.decode?.().catch(() => {})
}

const DRAG_MIN = 4 // px the pointer moves before a press is a drag, not a click

// One zoomable picture. Both pictures of the dialog get the same zoom, so they show the same
// spot. A click zooms in there, or fits again; a drag moves a zoomed picture.
function ZoomFrame({
  zoom,
  frame,
  old,
  children,
}: {
  zoom: Zoom
  frame: RefObject<HTMLDivElement | null>
  old: ReactNode // the picture of the image before, on its way out
  children: ReactNode
}) {
  const press = useRef<{ x: number; y: number; start: { x: number; y: number } } | null>(null)
  const dragged = useRef(false)
  const [panning, setPanning] = useState(false)
  const end = () => {
    press.current = null
    setPanning(false)
  }
  const onPointerMove = (e: PointerEvent<HTMLDivElement>) => {
    if (!e.isPrimary) return
    const p = press.current
    if (!p) return
    const [dx, dy] = [e.clientX - p.x, e.clientY - p.y]
    if (!dragged.current) {
      if (!zoom.zoomed || Math.hypot(dx, dy) < DRAG_MIN) return
      dragged.current = true
      setPanning(true)
      // only now: a captured pointer would send a plain click here instead of to the box under it
      e.currentTarget.setPointerCapture?.(e.pointerId)
    }
    zoom.panTo(p.start.x + dx, p.start.y + dy)
  }
  return (
    <div
      ref={frame}
      className={`zoom-frame${zoom.zoomed ? ' zoomed' : ''}${panning ? ' panning' : ''}`}
      onPointerDown={(e) => {
        if (!e.isPrimary) return
        dragged.current = false
        if (e.button === 0) press.current = { x: e.clientX, y: e.clientY, start: zoom.position() }
      }}
      onPointerMove={onPointerMove}
      onPointerUp={end}
      onPointerCancel={end}
      onPointerLeave={() => !panning && end()}
      onClickCapture={(e) => dragged.current && e.stopPropagation()} // the end of a drag is not a click
      onClick={(e) => (zoom.zoomed ? zoom.fit() : zoom.zoomBy(2.5, e))}
    >
      <div
        className={`zoom-layer${zoom.view.smooth ? ' smooth' : ''}`}
        style={
          {
            transform: transformOf(zoom),
            '--zoom': zoom.view.s,
          } as CSSProperties
        }
      >
        {children}
      </div>
      {old}
    </div>
  )
}

// How many boxes of each kind are drawn on the result; kinds with none are left out.
function BoxLegend({ kept, lost, invented }: { kept: number; lost: number; invented: number }) {
  const { t } = useTranslation()
  return (
    <p className="legend">
      {kept > 0 && <span className="kept">{t('batch.dialog.kept', { n: kept })}</span>}
      {lost > 0 && <span className="lost">{t('batch.dialog.lost', { n: lost })}</span>}
      {invented > 0 && (
        <span className="invented" title={t('batch.dialog.newTitle')}>
          {t('batch.dialog.new', { n: invented })}
        </span>
      )}
    </p>
  )
}

// One image, large: before and after zoomed together, the check's call in the pinned title row,
// and how it was made. Opens on a running image too: the After side then says which step it is
// on and the step cards fill in. ‹ › (or the arrow keys) go through `keys` and around.
export function ItemDialog({
  item,
  keys,
  source,
  onGo,
  onClose,
}: {
  item: BatchItem
  keys: string[] // the images that can be opened, in the order shown on the page
  source: string | null // the photo's URL
  onGo: (key: string) => void
  onClose: () => void
}) {
  const { t } = useTranslation()
  const before = useRef<HTMLDivElement>(null)
  const after = useRef<HTMLDivElement>(null)
  const zoom = useZoom(before, after)
  const [boxes, setBoxes] = useState(true)

  // Another image: the dialog keeps showing the last one until the new pictures are decoded, then
  // swaps everything at once and lets the old pictures fade out over the new ones, so nothing
  // blinks. `shown` is what is on screen; `item` is what was asked for.
  const [last, setLast] = useState({ item, source })
  const [readyKey, setReadyKey] = useState(item.key)
  const [leaving, setLeaving] = useState<{ n: number; before: string | null; after: string | null; transform: string } | null>(null)
  const ready = readyKey === item.key
  if (ready && (last.item !== item || last.source !== source)) {
    if (last.item.key !== item.key) {
      if (prefersMotion())
        setLeaving({
          n: (leaving?.n ?? 0) + 1,
          before: last.source,
          after: pictureOf(last.item),
          transform: transformOf(zoom),
        })
      zoom.reset()
    }
    setLast({ item, source })
  }
  const shown = ready ? { item, source } : last
  const wanted = [source, pictureOf(item)]
  const load = useEffectEvent(() => Promise.all(wanted.map(decoded)))
  useEffect(() => {
    let alive = true
    const show = () => alive && setReadyKey(item.key)
    const timer = setTimeout(show, 500) // a slow picture does not hold the dialog back
    load().then(show)
    return () => {
      alive = false
      clearTimeout(timer)
    }
  }, [item.key])

  const at = keys.indexOf(item.key)
  const go = (n: 1 | -1) => {
    if (at < 0 || keys.length < 2) return
    onGo(keys[(at + n + keys.length) % keys.length])
  }
  const onKey = useEffectEvent((e: KeyboardEvent) => {
    if (e.ctrlKey || e.metaKey || e.altKey) return
    if (e.key === 'ArrowLeft') go(-1)
    else if (e.key === 'ArrowRight') go(1)
    else if (e.key === 'h' || e.key === 'H') setBoxes((b) => !b)
    else if (e.key === '+' || e.key === '=') zoom.zoomBy(ZOOM_STEP)
    else if (e.key === '-') zoom.zoomBy(1 / ZOOM_STEP)
    else if (e.key === '0') zoom.fit()
    else return
    e.preventDefault()
  })
  useEffect(() => {
    const listener = (e: KeyboardEvent) => onKey(e)
    window.addEventListener('keydown', listener)
    return () => window.removeEventListener('keydown', listener)
  }, [])

  const fading = (src: string | null | undefined) =>
    leaving &&
    src && (
      <img
        key={leaving.n}
        className="zoom-old"
        src={src}
        alt=""
        style={{ transform: leaving.transform }}
        onAnimationEnd={() => setLeaving(null)}
      />
    )

  const { result, job } = shown.item
  const v = result?.verification ?? null
  const name = stem(shown.item.file.name)
  const lost = v?.objects.filter((o) => !o.kept).length ?? 0
  const hasBoxes = v !== null && v.objects.length + v.invented_objects.length > 0
  const waiting = `${stepSummary(job) ?? t('batch.dialog.waiting')}…`

  const head = (
    <>
      <div className="item-title">
        <h3>{name}</h3>
        {v ? (
          <section className="item-check" aria-label={t('labels.check.region')}>
            <DecisionBadge decision={v.decision} />
            <CheckLine v={v} />
          </section>
        ) : (
          <span className="muted">{result ? (result.verification_error ?? t('batch.item.notChecked')) : waiting}</span>
        )}
      </div>
      <div className="item-actions">
        {at >= 0 && keys.length > 1 && (
          <div className="item-nav" role="group" aria-label={t('batch.dialog.images')}>
            <ArrowButton to="previous" onClick={() => go(-1)} />
            <span>{t('batch.dialog.position', { n: at + 1, total: keys.length })}</span>
            <ArrowButton to="next" onClick={() => go(1)} />
          </div>
        )}
        {result && <DownloadLink image={result.image} name={itemName(shown.item)} label={t('batch.dialog.download')} />}
        <button type="button" className="secondary" onClick={onClose} data-autofocus>
          {t('batch.dialog.close')}
        </button>
      </div>
    </>
  )

  return (
    <Dialog className="card item-dialog" label={`${name} · ${shown.item.look.label}`} head={head} onClose={onClose}>
      <div className="compare-grid">
        <figure>
          <ZoomFrame zoom={zoom} frame={before} old={fading(leaving?.before)}>
            {shown.source && (
              <CheckedImage
                src={shown.source}
                alt={t('batch.dialog.originalAlt')}
                before
                verification={boxes ? v : null}
                onBox={(box, size) => zoom.focusBox(box, size)}
              />
            )}
          </ZoomFrame>
          <figcaption>{t('batch.now.before')}</figcaption>
        </figure>
        <figure>
          <ZoomFrame zoom={zoom} frame={after} old={fading(leaving?.after)}>
            {result ? (
              <CheckedImage
                src={pictureOf(shown.item)!}
                verification={boxes ? v : null}
                onBox={(box, size) => zoom.focusBox(box, size)}
              />
            ) : (
              <div className="after-waiting">{waiting}</div>
            )}
          </ZoomFrame>
          <figcaption>
            {t('batch.now.after')} · {shown.item.look.label}
          </figcaption>
        </figure>
      </div>
      <div className="item-tools">
        {hasBoxes && (
          <>
            <BoxLegend kept={v.objects.length - lost} lost={lost} invented={v.invented_objects.length} />
            <button type="button" className="secondary" title={t('batch.dialog.toggleTitle')} onClick={() => setBoxes((b) => !b)}>
              {boxes ? t('batch.dialog.hideBoxes') : t('batch.dialog.showBoxes')}
            </button>
          </>
        )}
        {hasBoxes && boxes && <span className="muted item-hint">{t('batch.dialog.clickBox')}</span>}
        <ZoomControls zoom={zoom} />
      </div>
      {job && (
        <HowItWasMade
          job={job}
          weather={shown.item.look.weather}
          boxes={shown.item.boxes.length}
          labels={shown.item.boxes.filter((b) => b.category).length}
          source={shown.source}
          record={result ? { meta: result.meta ?? {}, name: itemName(shown.item) } : null}
          className=""
        />
      )}
    </Dialog>
  )
}
