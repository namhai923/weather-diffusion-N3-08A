import { useCallback, useEffect, useLayoutEffect, useRef, useState, type CSSProperties, type ReactNode, type Ref } from 'react'
import { useTranslation } from 'react-i18next'
import {
  exportZip,
  isFinished,
  summarize,
} from '../model/batch'
import { createBatchRun, useBatchRun, useCelebration } from '../model/batchRun'
import { isOpenable, matches, type Filter } from '../model/progress'
import { stem } from '../../../shared/lib/export'
import { TrashIcon } from '../../../shared/ui/icons/icons'
import { isImage, isJson, useFileDrop, useZoneHover } from '../../../shared/ui/fileDrop/useFileDrop'
import { Mascot } from '../../../shared/ui/mascot/Mascot'
import { prefersMotion } from '../../../shared/ui/motion/prefersMotion'
import { START_WEATHER, clearDayNote, lookOf, type Mode } from '../../../shared/lib/presets'
import type { RunTiming } from '../../../shared/lib/runTiming'
import type { Toasts } from '../../../shared/ui/toast/toasts'
import { RunCard } from '../../../shared/ui/run/RunCard'
import { useEstimate } from '../../../shared/ui/run/useRunTiming'
import { useLabels } from '../../../shared/ui/labels/useLabels'
import { LabelsInput } from '../../../shared/ui/labels/LabelsInput'
import type { FinishedRun } from '../../../shared/api/run'
import { AddTile, FilesInput } from './AddTile'
import { NowMaking, PhotoSheet } from './BatchLive'
import { BatchProgress } from './BatchProgress'
import { ItemDialog } from './ItemDialog'
import { PhotoTimeField, WeatherSettings } from '../../../shared/ui/weather/WeatherSettings'
import '../batch.css'

const MAX_PHOTOS = 200

// One chosen photo and its preview URL (null where the browser cannot make one, e.g. tests).
// `turn`: its place among the photos added with it, so they pop in one after another.
type Picked = { file: File; url: string | null; turn: number }

const sameFile = (a: File, b: File) => a.name === b.name && a.size === b.size && a.lastModified === b.lastModified

// the last photos of a big add do not wait for all the others
const MAX_TURN = 12
const LEAVE_MS = 300

// The big zone of an empty batch. The whole card takes drops; a click anywhere on this zone
// opens the picker, so the button is only its look (a <span>).
function ImportZone({
  dragging,
  onFiles,
  ref,
}: {
  dragging: boolean
  onFiles: (files: File[]) => void
  ref: Ref<HTMLLabelElement>
}) {
  const { t } = useTranslation()
  const { hovered, hoverProps } = useZoneHover()
  return (
    <label ref={ref} className={`empty import-drop drop-zone${dragging ? ' over' : hovered ? ' hovered' : ''}`} {...hoverProps}>
      <Mascot size={64} grin={dragging || hovered} />
      <b>{dragging ? t('batch.import.letGo') : t('batch.import.drop')}</b>
      <span>{t('batch.import.or')}</span>
      <span className="secondary choose-files">
        {t('batch.import.choose')}
        <FilesInput label={t('batch.import.photosInput')} onFiles={onFiles} />
      </span>
      <small>{t('batch.import.limit', { max: MAX_PHOTOS })}</small>
    </label>
  )
}

// The import zone and the grid's "Add photos" tile are one thing in two sizes: when the first
// photos come in (or the last one goes) it moves from the one's place to the other's, and takes
// the keyboard focus along. `before` is called just before that change.
function useZoneMorph(empty: boolean) {
  const adder = useRef<HTMLLabelElement>(null)
  const from = useRef<{ rect: DOMRect; focused: boolean } | null>(null)
  const before = () => {
    const el = adder.current
    if (el) from.current = { rect: el.getBoundingClientRect(), focused: el.contains(document.activeElement) }
  }
  useLayoutEffect(() => {
    const was = from.current
    const el = adder.current
    from.current = null
    if (!was || !el) return
    if (was.focused) el.querySelector('input')?.focus({ preventScroll: true })
    const now = el.getBoundingClientRect()
    if (!prefersMotion() || !now.width || !was.rect.width) return
    el.animate?.(
      [
        {
          transformOrigin: '0 0',
          transform: `translate(${was.rect.left - now.left}px, ${was.rect.top - now.top}px) scale(${was.rect.width / now.width}, ${was.rect.height / now.height})`,
          opacity: 0.3,
        },
        { transformOrigin: '0 0', transform: 'none', opacity: 1 },
      ],
      { duration: 380, easing: 'cubic-bezier(0.2, 0.8, 0.2, 1)' },
    )
  }, [empty])
  return { adder, before }
}

// A small preview of one chosen photo, with a button to take it out of the batch. It pops in
// when added (once its picture is there: a pop on an empty tile is not seen) and shrinks away
// when removed, alone or with all the others (`clearing`).
function PhotoThumb({
  file,
  src,
  turn,
  clearing,
  labelled,
  onRemove,
}: {
  file: File
  src: string | null
  turn: number
  clearing: boolean
  labelled: boolean | null
  onRemove: () => void
}) {
  const { t } = useTranslation()
  const [removing, setRemoving] = useState(false)
  const [loaded, setLoaded] = useState(src === null)
  const leaving = removing || clearing
  const show = () => setLoaded(true)
  function remove() {
    if (!prefersMotion()) return onRemove()
    setRemoving(true)
    setTimeout(onRemove, LEAVE_MS)
  }
  return (
    <li
      className={`photo-thumb${leaving ? ' leaving' : loaded ? '' : ' loading'}`}
      style={{ '--turn': Math.min(turn, MAX_TURN) } as CSSProperties}
    >
      {/* the frame lifts when pointed at, with all that is on it, and the photo zooms inside it */}
      <span className="thumb-frame">
        {src ? <img src={src} alt="" loading="lazy" decoding="async" onLoad={show} onError={show} /> : <span className="thumb-blank" />}
        <button type="button" className="thumb-remove" aria-label={t('batch.thumb.removeName', { name: file.name })} title={t('batch.thumb.remove')} disabled={leaving} onClick={remove}>
          <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.5" strokeLinecap="round" aria-hidden="true">
            <path d="M6 6l12 12M18 6L6 18" />
          </svg>
        </button>
        {labelled !== null && (
          <span className={`thumb-tag${labelled ? ' ok' : ''}`}>{labelled ? t('batch.thumb.labels') : t('batch.thumb.noLabels')}</span>
        )}
      </span>
      <span className="thumb-name" title={file.name}>
        {stem(file.name)}
      </span>
    </li>
  )
}

// Many photos in one weather, one after another, each checked like a single image.
// onSendToReview: every finished image goes to the review queue, through the app.
export function BatchView({
  header,
  timing,
  toasts,
  active = true,
  onShow,
  onSendToReview,
  onOpenReview,
  openKey: shownKey,
  onOpenItem,
  onStatus,
}: {
  header: ReactNode
  timing: RunTiming // shared with single: a finished batch records its mean time per image
  toasts?: Toasts // what an add left out; a batch that ends while another tab is shown
  active?: boolean // this view is the one shown
  onShow?: () => void
  onSendToReview: (run: FinishedRun) => void
  onOpenReview?: () => void
  // the item whose dialog is open, when the app keeps it in the URL (#/batch/:key)
  openKey?: string | null
  onOpenItem?: (key: string | null) => void
  onStatus?: (status: string | null) => void // shown next to the tab while the batch runs
}) {
  const { t } = useTranslation()
  // the chosen photos with their previews; a preview is freed when its photo is removed or the view goes away
  const [picked, setPicked] = useState<Picked[]>([])
  const pickedRef = useRef<Picked[]>([])
  useEffect(() => () => pickedRef.current.forEach((p) => p.url && URL.revokeObjectURL(p.url)), [])
  const photos = picked.map((p) => p.file)
  const labelsInput = useLabels('bdd', photos.map((p) => p.name), toasts) // BDD labels, pasted or from a file, matched by file name
  const [weather, setWeather] = useState(START_WEATHER) // one weather for the whole batch
  const [useDiffusion, setUseDiffusion] = useState(false)
  const [now, setNow] = useState(() => Date.now())
  const [ownKey, setOwnKey] = useState<string | null>(null)
  const openKey = shownKey !== undefined ? shownKey : ownKey
  const setOpenKey = onOpenItem ?? setOwnKey
  const closeDialog = useCallback(() => setOpenKey(null), [setOpenKey])

  // the batch run (model/batchRun) owns the items and the queue; this view only renders it
  const [batch] = useState(() => createBatchRun({ timing }))
  useEffect(() => batch.setOnFinished(onSendToReview), [batch, onSendToReview])
  const { items, state, startedAt, finishedAt } = useBatchRun(batch)

  useEffect(() => {
    if (state !== 'running') return
    const timer = setInterval(() => setNow(Date.now()), 1000)
    return () => clearInterval(timer)
  }, [state])

  const mode: Mode = useDiffusion ? 'diffusion' : 'preview'
  const plannedCount = photos.length // one output per photo
  const estimate = useEstimate(timing, mode)
  const perImage = estimate.seconds
  const clearNote = clearDayNote(weather)
  const labels = labelsInput.labels
  const hasLabels = (f: File) => labels.forPhoto(f.name) !== undefined

  const [filter, setFilter] = useState<Filter>('all') // the result tile that filters the photos

  function start() {
    setFilter('all')
    setNow(Date.now())
    batch.start({ photos, look: lookOf(weather), labelsFor: labels.forPhoto, useDiffusion })
  }

  const { adder, before: beforeMorph } = useZoneMorph(photos.length === 0)
  function updatePicked(next: Picked[]) {
    if ((next.length === 0) !== (pickedRef.current.length === 0)) beforeMorph()
    pickedRef.current = next
    setPicked(next)
  }

  // add photos to the batch: photos already in it are skipped, at most MAX_PHOTOS in all
  function addPhotos(files: File[]) {
    const current = pickedRef.current
    const fresh = files.filter(isImage).filter((f, n, all) => !current.some((p) => sameFile(p.file, f)) && all.findIndex((g) => sameFile(g, f)) === n)
    const duplicates = files.filter(isImage).length - fresh.length
    const room = Math.max(0, MAX_PHOTOS - current.length)
    const added = fresh.slice(0, room).map((file, turn) => ({
      file,
      turn,
      url: typeof URL.createObjectURL === 'function' ? URL.createObjectURL(file) : null,
    }))
    const notes = [
      duplicates > 0 && t('batch.toast.duplicates', { n: duplicates }),
      fresh.length > room && t('batch.toast.overLimit', { n: fresh.length - room, max: MAX_PHOTOS }),
    ].filter(Boolean)
    const left = files.filter(isImage).length - added.length
    if (left > 0)
      toasts?.show({
        tone: 'warn',
        title: t('batch.toast.leftOut', { count: left }),
        body: `${notes.join(', ')}.`.replace(/^./, (c) => c.toUpperCase()),
      })
    updatePicked([...current, ...added])
    return added.map((p) => p.file)
  }

  // photos added to a running batch go to the end of its remaining list
  function addToRun(files: File[]) {
    batch.add(addPhotos(files.filter(isImage)), labels.forPhoto)
  }

  // a waiting photo taken out of a running batch leaves the batch's photos too
  function takeOut(key: string) {
    const item = items.find((i) => i.key === key)
    if (!item) return
    batch.remove(key)
    const n = pickedRef.current.findIndex((p) => p.file === item.file)
    if (n >= 0) removePhoto(n)
  }

  const urlOf = (file: File) => picked.find((p) => p.file === file)?.url ?? null

  function removePhoto(index: number) {
    if (index < 0) return
    const gone = pickedRef.current[index]
    if (gone?.url) URL.revokeObjectURL(gone.url)
    updatePicked(pickedRef.current.filter((_, n) => n !== index))
  }

  // Remove all: they shrink away together, then go
  const [clearing, setClearing] = useState(false)
  function removeAllPhotos() {
    if (!prefersMotion()) return clearPhotos()
    setClearing(true)
    setTimeout(clearPhotos, LEAVE_MS)
  }

  function clearPhotos() {
    setClearing(false)
    pickedRef.current.forEach((p) => p.url && URL.revokeObjectURL(p.url))
    updatePicked([])
  }

  function download() {
    const blob = new Blob([exportZip(items) as BlobPart], { type: 'application/zip' })
    const url = URL.createObjectURL(blob)
    const a = document.createElement('a')
    a.href = url
    a.download = 'weathergen-batch.zip'
    a.click()
    setTimeout(() => URL.revokeObjectURL(url), 1000)
  }

  const sum = summarize(items)
  const finished = items.filter(isFinished).length
  const elapsed = startedAt ? Math.max(0, ((finishedAt ?? now) - startedAt) / 1000) : 0
  // throughput so far (two in flight), else the typical time per image
  const doneCount = sum.done + sum.failed
  const avg = doneCount > 0 && elapsed > 0 ? elapsed / doneCount : perImage
  const celebrate = useCelebration(state, sum.done > 0 && sum.done === items.length, active)
  const openItem = items.find((i) => i.key === openKey) ?? null
  // the dialog's ‹ › go through the images the filter shows (all when the open one is not among them)
  const openable = items.filter(isOpenable)
  const inFilter = openable.filter((i) => matches(i, filter))
  const dialogKeys = (inFilter.some((i) => i.key === openKey) ? inFilter : openable).map((i) => i.key)
  const running = state === 'running' || state === 'paused'
  // a batch that ends while another tab is shown says so
  const lastState = useRef(state)
  useEffect(() => {
    const was = lastState.current
    lastState.current = state
    if (state !== 'finished' || was === 'finished' || active) return
    const all = batch.getSnapshot().items
    const s = summarize(all)
    const cancelled = all.filter((i) => i.status === 'cancelled').length
    const parts = [
      t('batch.toast.pass', { n: s.pass }),
      t('batch.toast.review', { n: s.review }),
      t('batch.toast.reject', { n: s.reject }),
      s.failed > 0 && t('batch.toast.failed', { n: s.failed }),
      cancelled > 0 && t('batch.toast.cancelled', { n: cancelled }),
    ].filter(Boolean)
    toasts?.show({
      tone: s.failed > 0 ? 'warn' : 'done',
      title: t('batch.toast.done', { count: s.done }),
      body: parts.join(' · '),
      action: onShow && { label: t('toast.show'), run: onShow },
    })
  }, [state, active, batch, toasts, onShow, t])

  const status =
    state === 'paused'
      ? t('batch.status.paused')
      : state === 'running'
        ? t('batch.status.running', { finished, total: items.length })
        : null
  useEffect(() => onStatus?.(status), [status, onStatus])

  // photos and a labels file, dropped on the import card or chosen in its drop zone
  const takeFiles = (files: File[]) => {
    if (running) return
    const images = files.filter(isImage)
    const json = files.find(isJson)
    if (images.length) addPhotos(images)
    if (json) void labelsInput.setFile(json)
  }
  const { dragging, dropProps } = useFileDrop(takeFiles)

  return (
    <>
      <main className="main">
        {header}


        {items.length === 0 ? (
          <section
            className={`card batch-import${dragging ? ' dragging' : ''}`}
            aria-label={t('batch.import.title')}
            {...dropProps}
          >
            <div className="card-head">
              <h3>{t('batch.import.title')}</h3>
              {photos.length > 0 && (
                <span className="import-count">
                  <span>
                    <b>{t('batch.import.count', { count: photos.length })}</b>{' '}
                    {t('batch.import.ofMax', { max: MAX_PHOTOS })}
                  </span>
                  <button type="button" className="secondary bin-button" onClick={removeAllPhotos} disabled={clearing}>
                    <TrashIcon />
                    {t('batch.import.removeAll')}
                  </button>
                </span>
              )}
            </div>
            {photos.length === 0 ? (
              <ImportZone dragging={dragging} onFiles={takeFiles} ref={adder} />
            ) : (
              <ul className="photo-grid" aria-label={t('batch.import.chosen')}>
                {photos.length < MAX_PHOTOS && (
                  <AddTile dragging={dragging} onFiles={takeFiles} ref={adder} />
                )}
                {picked.map((p) => (
                  <PhotoThumb
                    key={`${p.file.name}:${p.file.size}:${p.file.lastModified}`}
                    file={p.file}
                    src={p.url}
                    turn={p.turn}
                    clearing={clearing}
                    labelled={labels.given ? hasLabels(p.file) : null}
                    onRemove={() => removePhoto(pickedRef.current.findIndex((q) => q.file === p.file))}
                  />
                ))}
              </ul>
            )}
            <LabelsInput
              state={labelsInput}
              photos={photos}
              lead={
                photos.length > 0 && (
                  <PhotoTimeField
                    label={t('batch.import.takenAt')}
                    value={weather.source_timeofday}
                    onChange={(source_timeofday) => setWeather({ ...weather, source_timeofday })}
                  />
                )
              }
            />
          </section>
        ) : (
          <>
            <BatchProgress
              items={items}
              state={state}
              elapsed={elapsed}
              perImage={avg}
              celebrate={celebrate}
              filter={filter}
              onFilter={setFilter}
              batch={batch}
              onDownload={download}
              onOpenReview={onOpenReview}
            />

            <PhotoSheet
              items={items}
              urlOf={urlOf}
              showLabels={labels.given}
              state={state}
              filter={filter}
              onFilter={setFilter}
              onOpen={setOpenKey}
              onRemove={takeOut}
              onAdd={running && items.length < MAX_PHOTOS ? addToRun : null}
            />

            <NowMaking
              items={items}
              urlOf={urlOf}
              state={state}
              estimate={Math.max(1, Math.round(perImage))}
              onOpen={setOpenKey}
              onResume={batch.resume}
            />
          </>
        )}
      </main>

      <aside className="settings" aria-label={t('batch.settings')}>
        <fieldset className="settings-lock" disabled={running}>
          <WeatherSettings name="batch" weather={weather} onChange={setWeather} />

          <RunCard
            label={t('batch.run.label')}
            note={t('batch.run.note')}
            useDiffusion={useDiffusion}
            onUseDiffusion={setUseDiffusion}
            estimate={estimate}
            photos={plannedCount}
            seed={weather.seed}
            onSeed={(seed) => setWeather({ ...weather, seed })}
          >
            {(eta, etaId) => (
              <>
                {clearNote && <p className={`hint${clearNote.warn ? ' warn' : ''}`}>{clearNote.text}</p>}
                {state === 'finished' ? (
                  <button type="button" className="primary" onClick={batch.reset}>
                    {t('batch.run.new')}
                  </button>
                ) : (
                  <button
                    type="button"
                    className="primary"
                    aria-describedby={running ? undefined : etaId}
                    onClick={start}
                    disabled={running || plannedCount === 0 || labels.error !== null}
                  >
                    {running ? (
                      t('batch.run.generating')
                    ) : (
                      <>
                        {plannedCount ? t('batch.run.generateCount', { count: plannedCount }) : t('batch.run.generate')} {eta}
                      </>
                    )}
                  </button>
                )}
              </>
            )}
          </RunCard>
        </fieldset>
      </aside>

      {openItem && (
        <ItemDialog item={openItem} keys={dialogKeys} source={urlOf(openItem.file)} onGo={setOpenKey} onClose={closeDialog} />
      )}
    </>
  )
}
