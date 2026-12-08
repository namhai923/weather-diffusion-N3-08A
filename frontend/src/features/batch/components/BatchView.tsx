import { useCallback, useEffect, useRef, useState, type ReactNode } from 'react'
import { type Verification } from '../../../shared/api/client'
import {
  exportZip,
  isFinished,
  itemName,
  summarize,
  type BatchItem,
} from '../model/batch'
import { createBatchRun, useBatchRun } from '../model/batchRun'
import { stem } from '../../../shared/lib/export'
import { Mascot, WeatherIcon } from '../../../shared/ui/icons'
import { isImage, isJson, useFileDrop } from '../../../shared/ui/useFileDrop'
import { START_WEATHER, clearDayNote, lookOf, type Mode } from '../../../shared/lib/presets'
import { formatDuration, type RunTiming } from '../../../shared/lib/runTiming'
import { Dialog } from '../../../shared/ui/Dialog'
import { FilterGroup } from '../../../shared/ui/FilterGroup'
import { RunCard } from '../../../shared/ui/run/RunCard'
import { useEstimate } from '../../../shared/ui/run/useRunTiming'
import { CheckedImage, LabelCheck } from '../../../shared/ui/labels/LabelCheck'
import { useLabels } from '../../../shared/ui/labels/useLabels'
import { LabelsInput } from '../../../shared/ui/labels/LabelsInput'
import { stepSummary, type FinishedRun } from '../../../shared/api/run'
import { WeatherSettings } from '../../../shared/ui/weather/WeatherSettings'
import '../batch.css'

const MAX_PHOTOS = 200

type Filter = 'all' | Verification['decision'] | 'failed'

const DECISION_LABEL = { pass: 'Pass', review: 'Review', reject: 'Reject' } as const

// One chosen photo and its preview URL (null where the browser cannot make one, e.g. tests).
type Picked = { file: File; url: string | null }

const sameFile = (a: File, b: File) => a.name === b.name && a.size === b.size && a.lastModified === b.lastModified

// A small preview of one chosen photo, with a button to take it out of the batch.
function PhotoThumb({
  file,
  src,
  labelled,
  onRemove,
}: {
  file: File
  src: string | null
  labelled: boolean | null
  onRemove: () => void
}) {
  return (
    <li className="photo-thumb">
      {src ? <img src={src} alt="" loading="lazy" decoding="async" /> : <span className="thumb-blank" />}
      <button type="button" className="thumb-remove" aria-label={`Remove ${file.name}`} title="Remove" onClick={onRemove}>
        <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.5" strokeLinecap="round" aria-hidden="true">
          <path d="M6 6l12 12M18 6L6 18" />
        </svg>
      </button>
      <span className="thumb-name" title={file.name}>
        {stem(file.name)}
      </span>
      {labelled !== null && (
        <span className={`thumb-tag${labelled ? ' ok' : ''}`}>{labelled ? 'labels' : 'no labels'}</span>
      )}
    </li>
  )
}

function StatusBadge({ item }: { item: BatchItem }) {
  const v = item.result?.verification
  if (item.status === 'done' && v) return <span className={`badge ${v.decision}`}>{DECISION_LABEL[v.decision]}</span>
  if (item.status === 'done') return <span className="status-pill">Not checked</span>
  if (item.status === 'failed')
    return (
      <span className="status-pill failed" title={item.error ?? undefined}>
        Failed
      </span>
    )
  const step = item.status === 'running' ? stepSummary(item.job) : null
  if (step) return <span className="status-pill running">{step}</span>
  // running without steps: an older server that does not report them
  const text = { waiting: 'Waiting', queued: 'In line', running: 'Working', cancelled: 'Cancelled' } as const
  return <span className="status-pill">{text[item.status as keyof typeof text]}</span>
}

// Before/after and the label check of one finished image.
function ItemDialog({ item, onClose }: { item: BatchItem; onClose: () => void }) {
  const [original, setOriginal] = useState<string | null>(null)
  useEffect(() => {
    let alive = true
    const reader = new FileReader()
    reader.onload = () => alive && setOriginal(String(reader.result))
    reader.readAsDataURL(item.file)
    return () => {
      alive = false
      reader.abort()
    }
  }, [item.file])
  const result = item.result
  const title = `${stem(item.file.name)} · ${item.look.label}`
  return (
    <Dialog className="card item-dialog" label={title} onClose={onClose}>
        <div className="card-head">
          <h3>{title}</h3>
          <button type="button" className="secondary" onClick={onClose} data-autofocus>
            Close
          </button>
        </div>
        {result && (
          <>
            <div className="compare-grid">
              <figure>
                {original && <img src={original} alt="original" />}
                <figcaption>Before</figcaption>
              </figure>
              <figure>
                <CheckedImage src={`data:image/jpeg;base64,${result.image}`} verification={result.verification} />
                <figcaption>After · {item.look.label}</figcaption>
              </figure>
            </div>
            <LabelCheck
              verification={result.verification}
              error={result.verification_error}
              actions={
                <a className="secondary" href={`data:image/jpeg;base64,${result.image}`} download={`${itemName(item)}.jpg`}>
                  Download image
                </a>
              }
            />
          </>
        )}
    </Dialog>
  )
}

// Many photos in one weather, one after another, each checked like a single image.
// onSendToReview: every finished image goes to the review queue, through the app.
export function BatchView({
  header,
  timing,
  onSendToReview,
  onOpenReview,
  openKey: shownKey,
  onOpenItem,
}: {
  header: ReactNode
  timing: RunTiming // shared with single: a finished batch records its mean time per image
  onSendToReview: (run: FinishedRun) => void
  onOpenReview?: () => void
  // the item whose dialog is open, when the app keeps it in the URL (#/batch/:key)
  openKey?: string | null
  onOpenItem?: (key: string | null) => void
}) {
  // the chosen photos with their previews; a preview is freed when its photo is removed or the view goes away
  const [picked, setPicked] = useState<Picked[]>([])
  const pickedRef = useRef<Picked[]>([])
  useEffect(() => () => pickedRef.current.forEach((p) => p.url && URL.revokeObjectURL(p.url)), [])
  const photos = picked.map((p) => p.file)
  const [addNote, setAddNote] = useState<string | null>(null) // what the last add left out
  const labelsInput = useLabels('bdd') // a BDD labels file or its JSON pasted, matched by file name
  const [weather, setWeather] = useState(START_WEATHER) // one weather for the whole batch
  const [useDiffusion, setUseDiffusion] = useState(false)
  const [now, setNow] = useState(() => Date.now())
  const [filter, setFilter] = useState<Filter>('all')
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

  function start() {
    setFilter('all')
    setNow(Date.now())
    batch.start({ photos, look: lookOf(weather), labelsFor: labels.forPhoto, useDiffusion })
  }

  function updatePicked(next: Picked[]) {
    pickedRef.current = next
    setPicked(next)
  }

  // add photos to the batch: photos already in it are skipped, at most MAX_PHOTOS in all
  function addPhotos(files: File[]) {
    const current = pickedRef.current
    const fresh = files.filter(isImage).filter((f, n, all) => !current.some((p) => sameFile(p.file, f)) && all.findIndex((g) => sameFile(g, f)) === n)
    const duplicates = files.filter(isImage).length - fresh.length
    const room = Math.max(0, MAX_PHOTOS - current.length)
    const added = fresh.slice(0, room).map((file) => ({
      file,
      url: typeof URL.createObjectURL === 'function' ? URL.createObjectURL(file) : null,
    }))
    const notes = [
      duplicates > 0 && `${duplicates} already in the batch`,
      fresh.length > room && `${fresh.length - room} over the limit of ${MAX_PHOTOS}`,
    ].filter(Boolean)
    setAddNote(notes.length ? `Left out: ${notes.join(', ')}.` : null)
    updatePicked([...current, ...added])
  }

  function removePhoto(index: number) {
    const gone = pickedRef.current[index]
    if (gone?.url) URL.revokeObjectURL(gone.url)
    setAddNote(null)
    updatePicked(pickedRef.current.filter((_, n) => n !== index))
  }

  function removeAllPhotos() {
    pickedRef.current.forEach((p) => p.url && URL.revokeObjectURL(p.url))
    setAddNote(null)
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
  const remaining = items.filter((i) => !isFinished(i)).length
  const elapsed = startedAt ? Math.max(0, ((finishedAt ?? now) - startedAt) / 1000) : 0
  // throughput so far (two in flight), else the typical time per image
  const doneCount = sum.done + sum.failed
  const avg = doneCount > 0 && elapsed > 0 ? elapsed / doneCount : perImage
  const percent = items.length ? Math.round((finished / items.length) * 100) : 0
  const rows = items.filter((i) =>
    filter === 'all'
      ? true
      : filter === 'failed'
        ? i.status === 'failed'
        : i.result?.verification?.decision === filter,
  )
  const openItem = items.find((i) => i.key === openKey) ?? null
  const running = state === 'running' || state === 'paused'

  // photos and a labels file dropped on the import card
  const { dragging, dropProps } = useFileDrop((files) => {
    if (running) return
    const images = files.filter(isImage)
    const json = files.find(isJson)
    if (images.length) addPhotos(images)
    if (json) void labelsInput.setFile(json)
  })

  return (
    <>
      <main className="main">
        {header}

        <div className="hello">
          <h2>Batch run</h2>
          <Mascot size={64} />
          <p className="bubble">Every image comes back. I mark the ones you should look at.</p>
        </div>

        {items.length === 0 ? (
          <section
            className={`card batch-import${dragging ? ' dragging' : ''}`}
            aria-label="Photos and labels"
            {...dropProps}
          >
            {dragging && <div className="drop-hint">Drop photos or a labels file</div>}
            <div className="card-head">
              <h3>Photos and labels</h3>
              {photos.length > 0 && (
                <span className="import-count">
                  <b>
                    {photos.length} photo{photos.length === 1 ? '' : 's'}
                  </b>{' '}
                  of {MAX_PHOTOS}
                  <button type="button" className="text-button small" onClick={removeAllPhotos}>
                    Remove all
                  </button>
                </span>
              )}
            </div>
            {photos.length === 0 ? (
              <label className="empty pick import-drop">
                <input
                  className="visually-hidden"
                  type="file"
                  accept="image/*"
                  multiple
                  aria-label="Photos"
                  onChange={(e) => {
                    addPhotos(Array.from(e.target.files ?? []))
                    e.target.value = ''
                  }}
                />
                <WeatherIcon name="clear" size={56} />
                <b>Drop clear-day photos here</b>
                <span>or click to choose them · up to {MAX_PHOTOS}</span>
              </label>
            ) : (
              <ul className="photo-grid" aria-label="Chosen photos">
                {picked.map((p, n) => (
                  <PhotoThumb
                    key={`${p.file.name}:${p.file.size}:${p.file.lastModified}`}
                    file={p.file}
                    src={p.url}
                    labelled={labels.from ? hasLabels(p.file) : null}
                    onRemove={() => removePhoto(n)}
                  />
                ))}
                {photos.length < MAX_PHOTOS && (
                  <li className="photo-add">
                    <label>
                      <input
                        className="visually-hidden"
                        type="file"
                        accept="image/*"
                        multiple
                        aria-label="Photos"
                        onChange={(e) => {
                          addPhotos(Array.from(e.target.files ?? []))
                          e.target.value = ''
                        }}
                      />
                      <span aria-hidden="true">+</span>
                      Add photos
                    </label>
                  </li>
                )}
              </ul>
            )}
            {addNote && <p className="hint warn">{addNote}</p>}
            <LabelsInput state={labelsInput} photos={photos} />
            <p className="hint">
              Photos and labels can be dropped anywhere on this card. Without labels, the check uses what the
              detector finds on the original.
            </p>
          </section>
        ) : (
          <>
            <section className="card progress-card" aria-label="Batch progress">
              <div className="progress-head">
                <h3>
                  {finished} of {items.length} images done
                  {state === 'paused' && ' · paused'}
                  <span className="batch-look">
                    <WeatherIcon name={items[0].look.icon} size={24} />
                    {items[0].look.label}
                  </span>
                </h3>
                <p>
                  {state === 'finished' ? (
                    <b>Finished in {formatDuration(elapsed)}</b>
                  ) : (
                    <b>≈ {formatDuration(remaining * avg)} left</b>
                  )}{' '}
                  · {avg.toFixed(1)} s per image · ≈ {Math.round(3600 / avg)} images/hour
                </p>
              </div>
              <div
                className="bar"
                role="progressbar"
                aria-label="Batch progress"
                aria-valuemin={0}
                aria-valuemax={100}
                aria-valuenow={percent}
              >
                <span style={{ width: `${percent}%` }} />
              </div>
              <div className="batch-actions">
                {state === 'running' && (
                  <button type="button" className="secondary" onClick={batch.pause}>
                    Pause
                  </button>
                )}
                {state === 'paused' && (
                  <button type="button" className="secondary" onClick={batch.resume}>
                    Resume
                  </button>
                )}
                {running && items.some((i) => i.status === 'waiting') && (
                  <button type="button" className="text-button" onClick={batch.cancelRest}>
                    Cancel the rest
                  </button>
                )}
                {sum.done > 0 && (
                  <button type="button" className="secondary" onClick={download}>
                    Download results (.zip)
                  </button>
                )}
                {sum.done > 0 && onOpenReview && (
                  <button type="button" className="secondary" onClick={onOpenReview}>
                    Open review queue
                  </button>
                )}
              </div>
            </section>

            <section className="summary" aria-label="Results so far">
              <div className="summary-tile tone-pass">
                <b>{sum.pass}</b>Pass<small>kept as is</small>
              </div>
              <div className="summary-tile tone-review">
                <b>{sum.review}</b>Review<small>need a look</small>
              </div>
              <div className="summary-tile tone-reject">
                <b>{sum.reject}</b>Reject<small>you still decide</small>
              </div>
              <div className="summary-tile tone-kept">
                <b>{sum.baseline ? (sum.kept / sum.baseline).toFixed(2) : '–'}</b>Labels kept
                <small>
                  {sum.kept} of {sum.baseline} objects
                </small>
              </div>
            </section>

            <section className="card queue" aria-label="Queue">
              <div className="card-head">
                <h3>Queue</h3>
                <FilterGroup
                  label="Show"
                  value={filter}
                  onChange={setFilter}
                  options={(['all', 'pass', 'review', 'reject', 'failed'] as const).map((f) => ({
                    value: f,
                    label: f === 'all' ? 'All' : f === 'failed' ? `Failed (${sum.failed})` : `${DECISION_LABEL[f]} (${sum[f]})`,
                  }))}
                />
              </div>
              <div className="table-wrap">
                <table>
                  <thead>
                    <tr>
                      <th scope="col">Image</th>
                      <th scope="col">Check</th>
                      <th scope="col" className="wide-only">
                        Labels kept
                      </th>
                      <th scope="col" className="num wide-only">
                        Time
                      </th>
                    </tr>
                  </thead>
                  <tbody>
                    {rows.map((i) => {
                      const v = i.result?.verification
                      return (
                        <tr key={i.key} className={i.status === 'running' ? 'busy' : undefined}>
                          <td>
                            {i.status === 'done' ? (
                              <button type="button" className="link-button" onClick={() => setOpenKey(i.key)}>
                                {stem(i.file.name)}
                              </button>
                            ) : (
                              stem(i.file.name)
                            )}
                            {!i.hasLabels && labels.from && <small className="no-labels"> no labels</small>}
                            {i.result?.source?.not_clear && (
                              <small className="source-tag" title="The generator expects clear-weather photos">
                                {' '}
                                {i.result.source.weather} original
                              </small>
                            )}
                          </td>
                          <td>
                            <StatusBadge item={i} />
                          </td>
                          <td className="wide-only">{v && v.baseline > 0 ? `${v.kept} / ${v.baseline}` : '–'}</td>
                          <td className="num wide-only">
                            {i.seconds !== null && (i.status === 'done' || i.status === 'running')
                              ? `${i.seconds.toFixed(0)} s`
                              : i.status === 'queued' && i.job?.eta_s
                                ? `≈ ${Math.round(i.job.eta_s)} s`
                                : '–'}
                          </td>
                        </tr>
                      )
                    })}
                  </tbody>
                </table>
                {rows.length === 0 && <p className="muted empty-rows">Nothing here yet.</p>}
              </div>
            </section>
          </>
        )}
      </main>

      <aside className="settings" aria-label="Batch settings">
        <fieldset className="settings-lock" disabled={running}>
          <WeatherSettings name="batch" weather={weather} onChange={setWeather}>
            <p className="hint">Every photo is made in this weather. For another, start a new batch.</p>
          </WeatherSettings>

          <RunCard label="Batch run" useDiffusion={useDiffusion} onUseDiffusion={setUseDiffusion} estimate={estimate} photos={plannedCount}>
            {clearNote && <p className={`hint${clearNote.warn ? ' warn' : ''}`}>{clearNote.text}</p>}
            {state === 'finished' ? (
              <button type="button" className="primary" onClick={batch.reset}>
                New batch
              </button>
            ) : (
              <button type="button" className="primary" onClick={start} disabled={running || plannedCount === 0 || labels.error !== null}>
                {running ? 'Generating…' : plannedCount ? `Generate ${plannedCount} image${plannedCount === 1 ? '' : 's'}` : 'Generate'}
              </button>
            )}
          </RunCard>
        </fieldset>
      </aside>

      {openItem && <ItemDialog item={openItem} onClose={closeDialog} />}
    </>
  )
}
