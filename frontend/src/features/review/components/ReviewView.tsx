import { useEffect, useEffectEvent, useState } from 'react'
import { type Job } from '../../../shared/api/client'
import { Mascot } from '../../../shared/ui/icons'
import { LabelEditor } from './LabelEditor'
import {
  autoDecision,
  currentLabels,
  exportReview,
  inQueue,
  labelsEqual,
  outputName,
  queueOrder,
  reviewStats,
  startLabels,
  type HumanDecision,
  type ReviewItem,
} from '../model/review'
import { useReviewQueue, type ReviewQueue } from '../model/reviewQueue'
import { failureText, runGeneration, stepSummary } from '../../../shared/api/run'
import { stem } from '../../../shared/lib/export'
import '../review.css'
import { FilterGroup } from '../../../shared/ui/FilterGroup'

type Show = 'after' | 'before' | 'flick'
type Filter = 'todo' | 'all'

const AUTO_LABEL = { pass: 'Pass', review: 'Review', reject: 'Reject' } as const
const MINE_LABEL: Record<HumanDecision, string> = { keep: 'Kept', fixed: 'Fixed', dump: 'Dumped' }
const CALL_LABEL: Record<HumanDecision, string> = {
  keep: 'kept as is',
  fixed: 'kept with fixed labels',
  dump: 'dumped',
}
const FLICK_MS = 700

// The original photo as a data URL (read once per item).
function useSourceUrl(item: ReviewItem | null) {
  const [url, setUrl] = useState<{ id: string; url: string } | null>(null)
  const source = item?.source
  const id = item?.id
  useEffect(() => {
    if (!source || !id) return
    let alive = true
    const reader = new FileReader()
    reader.onload = () => alive && setUrl({ id, url: String(reader.result) })
    reader.readAsDataURL(source)
    return () => {
      alive = false
      reader.abort()
    }
  }, [source, id])
  return url && url.id === id ? url.url : null
}

function AutoBadge({ item }: { item: ReviewItem }) {
  const a = autoDecision(item)
  return a ? (
    <span className={`badge ${a}`}>{AUTO_LABEL[a]}</span>
  ) : (
    <span className="status-pill">Not checked</span>
  )
}

// The human's last call on each generated image: keep as is, keep with fixed labels,
// regenerate or dump. Everything is saved in this browser; the export holds the kept
// images, their labels (BDD format) and decisions.csv.
// currentId / onSelect: the item shown, when the app keeps it in the URL (#/review/:id);
// without them the view keeps it itself.
export function ReviewView({
  reviewQueue,
  active,
  currentId: shownId,
  onSelect,
}: {
  reviewQueue: ReviewQueue
  active: boolean
  currentId?: string | null
  onSelect?: (id: string) => void
}) {
  const { items, loaded, storageError } = useReviewQueue(reviewQueue)
  const [includePassed, setIncludePassed] = useState(false)
  const [filter, setFilter] = useState<Filter>('todo')
  const [ownId, setOwnId] = useState<string | null>(null)
  const currentId = shownId !== undefined ? shownId : ownId
  const setCurrentId = onSelect ?? setOwnId
  const [show, setShow] = useState<Show>('after')
  const [flickBefore, setFlickBefore] = useState(false)
  const [holdBefore, setHoldBefore] = useState(false)
  const [regen, setRegen] = useState<{ id: string; job: Job | null } | null>(null)
  const [regenError, setRegenError] = useState<string | null>(null)

  const queue = queueOrder(items.filter((i) => inQueue(i, includePassed)))
  const todo = queue.filter((i) => !i.decision)
  const listed = filter === 'todo' ? todo : queue
  const current = queue.find((i) => i.id === currentId) ?? todo[0] ?? queue[0] ?? null
  const position = current ? queue.indexOf(current) : -1
  const stats = reviewStats(queue)
  const sourceUrl = useSourceUrl(current)

  const labels = current ? currentLabels(current) : []
  const edited = current?.edited != null
  const busy = regen !== null && regen.id === current?.id

  useEffect(() => {
    if (show !== 'flick') return
    const timer = setInterval(() => setFlickBefore((b) => !b), FLICK_MS)
    return () => clearInterval(timer)
  }, [show])

  const showBefore = holdBefore || show === 'before' || (show === 'flick' && flickBefore)

  function go(step: number) {
    if (queue.length === 0 || position < 0) return
    setCurrentId(queue[(position + step + queue.length) % queue.length].id)
  }

  function nextTodo(after: ReviewItem) {
    const rest = queue.slice(queue.indexOf(after) + 1).concat(queue.slice(0, queue.indexOf(after)))
    const next = rest.find((i) => !i.decision)
    setCurrentId(next ? next.id : after.id)
  }

  function decide(decision: HumanDecision) {
    if (!current || busy) return
    if (decision === 'keep' && edited) return
    if (decision === 'fixed' && !edited) return
    reviewQueue.update(current.id, { decision, decidedAt: new Date().toISOString() })
    nextTodo(current)
  }

  function changeLabels(next: typeof labels) {
    if (!current) return
    const same = labelsEqual(next, startLabels(current))
    reviewQueue.update(current.id, {
      edited: same ? null : next,
      // a call made on other labels no longer holds
      ...(current.decision && current.decision !== 'dump' ? { decision: null, decidedAt: null } : {}),
    })
  }

  async function regenerate() {
    if (!current || regen) return
    const item = current
    const weather = { ...item.weather, seed: item.weather.seed + 1 }
    setRegen({ id: item.id, job: null })
    setRegenError(null)
    try {
      const file = new File([item.source], item.sourceName, { type: item.source.type || 'image/jpeg' })
      const run = await runGeneration(
        { file, weather, useDiffusion: item.useDiffusion, labels: item.labels },
        ({ job, legacy }) => setRegen({ id: item.id, job: legacy ? null : job }),
      )
      reviewQueue.update(item.id, { result: run.result, weather, edited: null, decision: null, decidedAt: null, requested: true })
    } catch (e) {
      setRegenError(failureText(e))
    } finally {
      setRegen(null)
    }
  }

  function download() {
    const blob = new Blob([exportReview(items) as BlobPart], { type: 'application/zip' })
    const url = URL.createObjectURL(blob)
    const a = document.createElement('a')
    a.href = url
    a.download = 'weathergen-review.zip'
    a.click()
    setTimeout(() => URL.revokeObjectURL(url), 1000)
  }

  function clearReviewed() {
    const ids = items.filter((i) => i.decision).map((i) => i.id)
    if (ids.length === 0) return
    if (!window.confirm(`Remove ${ids.length} reviewed image(s) from this browser? Download the decisions first.`)) return
    reviewQueue.remove(ids)
  }

  // review keys: K F R D, arrows, hold Space for the original
  const onKeyDown = useEffectEvent((e: KeyboardEvent) => {
    const t = e.target as HTMLElement | null
    if (e.ctrlKey || e.metaKey || e.altKey || (t && /^(INPUT|SELECT|TEXTAREA)$/.test(t.tagName))) return
    const key = e.key.toLowerCase()
    if (key === 'k') decide('keep')
    else if (key === 'f') decide('fixed')
    else if (key === 'd') decide('dump')
    else if (key === 'r') void regenerate()
    else if (e.key === 'ArrowLeft') go(-1)
    else if (e.key === 'ArrowRight') go(1)
    else if (e.key === ' ') {
      e.preventDefault()
      setHoldBefore(true)
    }
  })
  useEffect(() => {
    if (!active) return
    const onKeyUp = (e: KeyboardEvent) => e.key === ' ' && setHoldBefore(false)
    window.addEventListener('keydown', onKeyDown)
    window.addEventListener('keyup', onKeyUp)
    return () => {
      window.removeEventListener('keydown', onKeyDown)
      window.removeEventListener('keyup', onKeyUp)
    }
  }, [active])

  const decided = items.filter((i) => i.decision).length
  const percent = queue.length ? Math.round((stats.reviewed / queue.length) * 100) : 0
  const regenStep = (() => {
    const job = regen?.job
    if (!job) return 'Working…'
    if (job.status === 'queued') return job.id ? 'Waiting for the GPU…' : 'Starting…'
    return stepSummary(job) ?? 'Working…'
  })()

  return (
    <>
      <main className="main">
        <header className="topbar">
          <h1>Review queue</h1>
          <p className="muted small">
            {storageError ?? 'Saved in this browser'}
          </p>
        </header>

        <div className="hello">
          <h2>Your call</h2>
          <Mascot size={64} />
          <p className="bubble">
            You make the last call. Only images <b>kept as is</b> count for the labels-kept score.
          </p>
        </div>

        {loaded && queue.length === 0 ? (
          <section className="card batch-empty" aria-label="Nothing to review">
            <span className="blob" aria-hidden="true" />
            <h3>Nothing to review yet</h3>
            <ol>
              <li>Run a batch: every finished image lands here.</li>
              <li>Or press “Send to review” under a single result.</li>
              <li>Images the check passed wait in the background; switch on “+ Passed” to review them too.</li>
            </ol>
            {!includePassed && items.length > 0 && (
              <button type="button" className="secondary" onClick={() => setIncludePassed(true)}>
                Show {items.length} passed image(s)
              </button>
            )}
          </section>
        ) : (
          <>
            <section className="card progress-card" aria-label="Review progress">
              <span className="blob" aria-hidden="true" />
              <div className="progress-head">
                <h3>
                  {stats.reviewed} of {queue.length} reviewed
                </h3>
                {stats.clearCalls > 0 && (
                  <p>
                    Auto-check agreed with you on{' '}
                    <b>
                      {stats.agreed} of {stats.clearCalls}
                    </b>
                  </p>
                )}
              </div>
              <div
                className="bar"
                role="progressbar"
                aria-label="Review progress"
                aria-valuenow={percent}
                aria-valuemin={0}
                aria-valuemax={100}
              >
                <span style={{ width: `${percent}%` }} />
              </div>
              <div className="review-stats">
                <p className="tone-pass">
                  <b>{stats.keep}</b> kept as is
                </p>
                <p className="tone-kept">
                  <b>{stats.fixed}</b> kept, labels fixed
                </p>
                <p className="tone-reject">
                  <b>{stats.dump}</b> dumped
                </p>
                <p className="tone-todo">
                  <b>{queue.length - stats.reviewed}</b> to go
                </p>
              </div>
            </section>

            {current && (
              <section className="card review-card" aria-label="Image under review">
                <div className="review-head">
                  <div className="review-nav">
                    <button type="button" className="round-button" aria-label="Previous image" onClick={() => go(-1)}>
                      ‹
                    </button>
                    <h3>
                      {stem(current.sourceName)} · {current.weatherName}{' '}
                      <span className="muted small">
                        {position + 1} of {queue.length}
                      </span>
                    </h3>
                    <button type="button" className="round-button" aria-label="Next image" onClick={() => go(1)}>
                      ›
                    </button>
                  </div>
                  <span className="review-auto">
                    Auto: <AutoBadge item={current} />
                  </span>
                  <div className="mode-switch" role="group" aria-label="Show">
                    {(['after', 'before', 'flick'] as const).map((s) => (
                      <button
                        key={s}
                        type="button"
                        aria-pressed={show === s}
                        title={s === 'flick' ? 'Flicks between them; or hold Space for the original' : undefined}
                        onClick={() => setShow(s)}
                      >
                        {s === 'after' ? 'After' : s === 'before' ? 'Before' : 'Flick'}
                      </button>
                    ))}
                  </div>
                </div>
                {current.result.verification?.reasons.length ? (
                  <p className="muted">Why: {current.result.verification.reasons.join(' · ')}</p>
                ) : (
                  !current.result.verification && (
                    <p className="muted">Not checked: {current.result.verification_error ?? 'the check did not run'}</p>
                  )
                )}

                <div className="review-stage">
                  <LabelEditor
                    key={`${current.id}:${current.weather.seed}`}
                    src={`data:image/jpeg;base64,${current.result.image}`}
                    alt="generated"
                    labels={labels}
                    start={startLabels(current)}
                    verification={current.result.verification}
                    onChange={changeLabels}
                    active={active && !busy}
                  />
                  {showBefore && sourceUrl && (
                    <img className="before-cover" src={sourceUrl} alt="original" />
                  )}
                  {showBefore && <span className="stage-tag">Before</span>}
                  {busy && (
                    <div className="stage-busy" role="status">
                      <b>Regenerating with seed {current.weather.seed + 1}</b>
                      <span>{regenStep}</span>
                    </div>
                  )}
                </div>

                {edited && (
                  <p className="edit-note">
                    <b>Labels changed.</b> This image can only be kept with fixed labels.{' '}
                    <button type="button" className="link-button" onClick={() => changeLabels(startLabels(current))}>
                      Reset labels
                    </button>
                  </p>
                )}
                {regenError && (
                  <p role="alert" className="error">
                    {regenError}
                  </p>
                )}

                <div className="decision-bar" role="group" aria-label="Decision">
                  {current.decision && (
                    <p className="your-call">
                      Your call: <b>{CALL_LABEL[current.decision]}</b>{' '}
                      <button
                        type="button"
                        className="link-button"
                        onClick={() => reviewQueue.update(current.id, { decision: null, decidedAt: null })}
                      >
                        Undo
                      </button>
                    </p>
                  )}
                  <button
                    type="button"
                    className={edited ? 'secondary' : 'primary'}
                    disabled={edited || busy}
                    title={edited ? 'You changed the labels' : undefined}
                    onClick={() => decide('keep')}
                  >
                    Keep as is <kbd>K</kbd>
                  </button>
                  <button
                    type="button"
                    className={edited ? 'primary' : 'secondary'}
                    disabled={!edited || busy}
                    title={edited ? undefined : 'Change a label first'}
                    onClick={() => decide('fixed')}
                  >
                    Keep with fixed labels <kbd>F</kbd>
                  </button>
                  <button type="button" className="secondary" disabled={busy || regen !== null} onClick={() => void regenerate()}>
                    Regenerate <kbd>R</kbd>
                  </button>
                  <button type="button" className="secondary danger" disabled={busy} onClick={() => decide('dump')}>
                    Dump <kbd>D</kbd>
                  </button>
                  <button type="button" className="text-button skip" onClick={() => nextTodo(current)}>
                    Skip for now
                  </button>
                </div>
              </section>
            )}
          </>
        )}
      </main>

      <aside className="settings" aria-label="Queue and export">
        <section className="card" aria-label="To review">
          <h3>To review</h3>
          <FilterGroup
            label="List"
            value={filter}
            onChange={setFilter}
            options={[
              { value: 'todo', label: `To do (${todo.length})` },
              { value: 'all', label: `All (${queue.length})` },
            ]}
          >
            <button type="button" aria-pressed={includePassed} onClick={() => setIncludePassed((v) => !v)}>
              + Passed
            </button>
          </FilterGroup>
          {listed.length > 0 ? (
            <ul className="review-list">
              {listed.map((i) => (
                <li key={i.id}>
                  <button
                    type="button"
                    className="review-row"
                    aria-current={i.id === current?.id ? 'true' : undefined}
                    onClick={() => setCurrentId(i.id)}
                  >
                    <img src={`data:image/jpeg;base64,${i.result.image}`} alt="" />
                    <span className="review-row-name">
                      <b>{stem(i.sourceName)}</b>
                      <small>{i.weatherName}</small>
                    </span>
                    <span className="review-row-state">
                      <AutoBadge item={i} />
                      <small className={i.decision ? `mine ${i.decision}` : 'mine'}>
                        {i.decision ? MINE_LABEL[i.decision] : 'to do'}
                      </small>
                    </span>
                  </button>
                </li>
              ))}
            </ul>
          ) : (
            <p className="muted small">{filter === 'todo' && queue.length ? 'All done here.' : 'Nothing here yet.'}</p>
          )}
          <p className="hint">Rejects first, then reviews. Passed images skip the queue unless you add them.</p>
        </section>

        <section className="card photo-card" aria-label="Export">
          <span className="blob yellow" aria-hidden="true" />
          <h3>Export</h3>
          <ul className="export-list">
            <li>kept images + labels (BDD JSON)</li>
            <li>
              <code>decisions.csv</code>: your call next to the auto-check, for threshold tuning
            </li>
          </ul>
          <button type="button" className="primary" disabled={decided === 0} onClick={download}>
            Download decisions (.zip)
          </button>
          <button type="button" className="text-button" disabled={decided === 0} onClick={clearReviewed}>
            Clear reviewed from this browser
          </button>
          {decided > 0 && (
            <p className="hint">
              {decided} reviewed · files named like <code>{outputName(items.find((i) => i.decision)!)}.jpg</code>
            </p>
          )}
        </section>

        <p className="hint keys">
          Keys: <b>K</b> keep · <b>F</b> keep fixed · <b>R</b> regenerate · <b>D</b> dump · <b>B</b> draw box · <b>V</b>{' '}
          select · <b>Del</b> delete box · <b>Space</b> hold for the original · <b>← →</b> previous / next
        </p>
      </aside>
    </>
  )
}
