import { useEffect, useRef, useState } from 'react'
import { useTranslation } from 'react-i18next'
import i18n from '../../../shared/i18n/i18n'
import { stepSummary } from '../../../shared/api/run'
import { stem } from '../../../shared/lib/export'
import { MascotAsleep } from '../../../shared/ui/mascot/Mascot'
import { HowItWasMade } from '../../../shared/ui/steps/StepGrid'
import { RunningFrame } from '../../../shared/ui/steps/RunProgress'
import type { BatchItem } from '../model/batch'
import { checkNote } from '../../../shared/lib/checkNote'
import { isOpenable, jobShare, matches, type Filter } from '../model/progress'
import { AddTile } from './AddTile'
import type { RunState } from '../model/batchRun'

// The check's call on an image that came back, on its picture; nothing before that.
function Verdict({ item }: { item: BatchItem }) {
  const { t } = useTranslation()
  const v = item.result?.verification
  if (item.status === 'done' && v) return <span className={`badge ${v.decision}`}>{t(`batch.tiles.${v.decision}.name`)}</span>
  if (item.status === 'done') return <span className="status-pill">{t('batch.item.notChecked')}</span>
  if (item.status === 'cancelled') return <span className="status-pill">{t('batch.item.cancelled')}</span>
  if (item.status === 'failed')
    return (
      <span className="status-pill failed" title={item.error ?? undefined}>
        {t('batch.item.failed')}
      </span>
    )
  return null
}

// The line under an image: why the check made its call, or where a photo on the server is.
// Called while rendering, so its words follow the language.
function noteOf(item: BatchItem): string {
  if (item.status === 'failed') return item.error ?? ''
  if (item.status === 'queued') return i18n.t('batch.item.inLine')
  if (item.status === 'running') return stepSummary(item.job) ?? i18n.t('batch.item.working') // an older server reports no steps
  const v = item.result?.verification
  return v ? checkNote(v) : ''
}

// Keys of the images that came back in the last few seconds: their result wipes in over the
// photo and the call stamps on. Images already back when the sheet first shows get none.
const FRESH_MS = 2000

function useFreshKeys(items: BatchItem[]): ReadonlySet<string> {
  const seen = useRef<Set<string> | null>(null)
  const [fresh, setFresh] = useState<ReadonlySet<string>>(new Set())
  const timers = useRef(new Set<ReturnType<typeof setTimeout>>())
  useEffect(() => () => timers.current.forEach(clearTimeout), [])
  useEffect(() => {
    const done = items.filter((i) => i.status === 'done').map((i) => i.key)
    if (seen.current === null) {
      seen.current = new Set(done)
      return
    }
    const came = done.filter((k) => !seen.current!.has(k))
    // a new batch starts over
    seen.current = new Set(done)
    if (came.length === 0) return
    setFresh((f) => new Set([...f, ...came]))
    const timer = setTimeout(() => {
      timers.current.delete(timer)
      setFresh((f) => new Set([...f].filter((k) => !came.includes(k))))
    }, FRESH_MS)
    timers.current.add(timer)
  }, [items])
  return fresh
}

// One photo of the batch. It keeps its place: its picture turns into the result right there.
function Thumb({
  item,
  src,
  showLabels,
  fresh,
  onOpen,
  onRemove,
}: {
  item: BatchItem
  src: string | null
  showLabels: boolean
  fresh: boolean // just came back
  onOpen: (key: string) => void
  onRemove?: (key: string) => void
}) {
  const { t } = useTranslation()
  const name = stem(item.file.name)
  const out = item.result?.image ? `data:image/jpeg;base64,${item.result.image}` : null
  const openable = isOpenable(item)
  const note = noteOf(item)
  const look = item.result?.source
  const inside = (
    <>
      <span className="thumb-frame">
        {src ? <img src={src} alt="" loading="lazy" decoding="async" /> : <span className="bthumb-blank" />}
        {out && <img className="bthumb-result" src={out} alt="" />}
        <span className="bthumb-tags">
          {!item.hasLabels && showLabels && <small>{t('batch.thumb.noLabels')}</small>}
          {look?.not_clear && (
            <small className="source-tag" title={t('batch.item.expectsClear')}>
              {t('batch.item.sourceWeather', { weather: look.weather })}
            </small>
          )}
        </span>
        <span className="bthumb-verdict">
          <Verdict item={item} />
        </span>
        {item.status === 'running' && (
          <span className="bthumb-progress">
            <i style={{ width: `${jobShare(item.job) * 100}%` }} />
          </span>
        )}
      </span>
      <span className="bthumb-name">{name}</span>
    </>
  )
  return (
    <li className={`bthumb ${item.status}${fresh ? ' fresh' : ''}`} data-key={item.key}>
      {openable ? (
        <button type="button" className="bthumb-open" aria-label={name} onClick={() => onOpen(item.key)} title={item.file.name}>
          {inside}
        </button>
      ) : (
        <div className="bthumb-open" title={item.file.name}>
          {inside}
        </div>
      )}
      <span className="bthumb-note" title={note || undefined}>
        {note}
      </span>
      {onRemove && item.status === 'waiting' && (
        <button type="button" className="thumb-remove" aria-label={t('batch.item.takeOutName', { name })} title={t('batch.item.takeOut')} onClick={() => onRemove(item.key)}>
          <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.5" strokeLinecap="round" aria-hidden="true">
            <path d="M6 6l12 12M18 6L6 18" />
          </svg>
        </button>
      )}
    </li>
  )
}

// All the batch's photos in the order they were added; each turns into its result in its own
// place ("develop in place"), so nothing moves while the batch runs. While it runs, photos can be
// added and waiting ones taken out. An image on the server or back from it opens its dialog.
// A long batch scrolls inside, following the photo being made unless the person is in the list.
export function PhotoSheet({
  items,
  urlOf,
  showLabels,
  state,
  filter,
  onFilter,
  onOpen,
  onRemove,
  onAdd,
}: {
  items: BatchItem[]
  urlOf: (file: File) => string | null
  showLabels: boolean // a labels file was given, so "no labels" is worth saying
  state: RunState
  filter: Filter
  onFilter: (filter: Filter) => void
  onOpen: (key: string) => void
  onRemove: (key: string) => void
  onAdd: ((files: File[]) => void) | null // null: the batch takes no more photos
}) {
  const { t } = useTranslation()
  const list = useRef<HTMLUListElement>(null)
  const fresh = useFreshKeys(items)
  const running = state === 'running' || state === 'paused'
  const shown = items.filter((i) => matches(i, filter))
  const failed = items.filter((i) => i.status === 'failed').length

  const working = items.find((i) => i.status === 'running')?.key ?? null
  useEffect(() => {
    const el = list.current
    if (!el || working === null || el.scrollHeight <= el.clientHeight || el.matches(':hover, :focus-within')) return
    const thumb = el.querySelector<HTMLElement>('.bthumb.running')
    if (!thumb) return
    const above = thumb.offsetTop < el.scrollTop
    const below = thumb.offsetTop + thumb.offsetHeight > el.scrollTop + el.clientHeight
    if (above || below) el.scrollTo({ top: thumb.offsetTop - 8, behavior: 'smooth' })
  }, [working])

  return (
    <section className="card photo-sheet" aria-label={t('batch.sheet.region')}>
      <div className="sheet-head">
        <h3>{t('batch.sheet.title')}</h3>
        {failed > 0 && filter !== 'failed' && (
          <button type="button" className="secondary sheet-filter" onClick={() => onFilter('failed')}>
            {t('batch.sheet.failed', { n: failed })}
          </button>
        )}
        {filter !== 'all' && (
          <button type="button" className="secondary sheet-filter" onClick={() => onFilter('all')}>
            {t('batch.sheet.showAll')}
          </button>
        )}
      </div>
      <ul className="bthumb-list" aria-label={t('batch.sheet.title')} ref={list}>
        {shown.map((i) => (
          <Thumb
            key={i.key}
            item={i}
            src={urlOf(i.file)}
            showLabels={showLabels}
            fresh={fresh.has(i.key)}
            onOpen={onOpen}
            onRemove={running ? onRemove : undefined}
          />
        ))}
        {onAdd && filter === 'all' && <AddTile label={t('batch.sheet.addToBatch')} photosOnly onFiles={onAdd} />}
      </ul>
      {shown.length === 0 && <p className="muted empty-rows">{t('batch.sheet.none')}</p>}
    </section>
  )
}

// "Now making" while nothing is on the server: the next photo is on its way, or the batch rests.
function Resting({ items, state, onResume }: { items: BatchItem[]; state: RunState; onResume: () => void }) {
  const { t } = useTranslation()
  if (state === 'running') return <p className="muted">{t('batch.now.startingNext')}</p>
  if (items.some((i) => i.status === 'queued')) return <p className="muted">{t('batch.now.finishingSent')}</p>
  const left = items.filter((i) => i.status === 'waiting').length
  return (
    <div className="now-asleep">
      <MascotAsleep />
      <p>
        <b>{t('batch.now.break')}</b>
        <span className="muted">{t('batch.now.stillWaiting', { count: left })}</span>
      </p>
      <button type="button" className="primary" onClick={onResume}>
        {t('batch.progress.resume')}
      </button>
    </div>
  )
}

// The image being made now, as on the single page: before, the After frame with its progress,
// and how it is made, step by step. Follows the batch from one image to the next.
export function NowMaking({
  items,
  urlOf,
  state,
  estimate,
  onOpen,
  onResume,
}: {
  items: BatchItem[]
  urlOf: (file: File) => string | null
  state: RunState
  estimate: number
  onOpen: (key: string) => void
  onResume: () => void
}) {
  const { t } = useTranslation()
  if (state !== 'running' && state !== 'paused') return null
  const item = items.find((i) => i.status === 'running') ?? items.find((i) => i.status === 'queued' && i.job !== null)
  if (!item) {
    return (
      <section className="card now-making" aria-label={t('batch.now.title')}>
        <div className="card-head">
          <h3>{t('batch.now.title')}</h3>
        </div>
        <Resting items={items} state={state} onResume={onResume} />
      </section>
    )
  }
  const src = urlOf(item.file)
  const boxes = item.boxes.length
  return (
    <section className="card now-making" aria-label={t('batch.now.title')}>
      <div className="card-head">
        <h3>
          {t('batch.now.title')}{' '}
          <button type="button" className="link-button file-name" onClick={() => onOpen(item.key)}>
            {stem(item.file.name)}
          </button>
        </h3>
      </div>
      <div className="now-pair">
        <figure>
          {src ? <img className="now-frame" src={src} alt="" /> : <span className="now-frame bthumb-blank" />}
          <figcaption>
            <b>{t('batch.now.before')}</b>
          </figcaption>
        </figure>
        <figure>
          <RunningFrame className="now-frame" job={item.job} source={src} estimate={estimate} />
          <figcaption>
            <b>{t('batch.now.after')}</b> <span className="file-name">· {item.look.label}</span>
          </figcaption>
        </figure>
      </div>
      {item.job && (
        <HowItWasMade
          job={item.job}
          weather={item.look.weather}
          boxes={boxes}
          labels={item.boxes.filter((b) => b.category).length}
          source={src}
          className=""
        />
      )}
    </section>
  )
}
