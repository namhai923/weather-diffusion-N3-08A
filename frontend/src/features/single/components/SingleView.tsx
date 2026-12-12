import { useEffect, useId, useLayoutEffect, useRef, useState, type CSSProperties, type ReactNode } from 'react'
import { useTranslation } from 'react-i18next'
import type { Job, Weather } from '../../../shared/api/client'
import { isImage, isJson, useFileDrop, useZoneHover } from '../../../shared/ui/fileDrop/useFileDrop'
import { DownloadLink } from '../../../shared/ui/download/DownloadLink'
import { DriftingClouds, Mascot, MascotLoader } from '../../../shared/ui/mascot/Mascot'
import { DropHint } from '../../../shared/ui/fileDrop/DropHint'
import { HoverTip } from '../../../shared/ui/tip/HoverTip'
import { useLabels } from '../../../shared/ui/labels/useLabels'
import { LabelsInput } from '../../../shared/ui/labels/LabelsInput'
import {
  START_WEATHER,
  clearDayNote,
  describeSource,
  describeWeather,
  lookOf,
  sourceWeatherName,
  weatherVerb,
  type Mode,
} from '../../../shared/lib/presets'
import { RunningFrame } from '../../../shared/ui/steps/RunProgress'
import { HowItWasMade } from '../../../shared/ui/steps/StepGrid'
import type { HandedPhoto } from '../model/handedPhoto'
import { outputName } from '../../../shared/lib/export'
import { failureText, runGeneration, stepSummary, type FinishedRun } from '../../../shared/api/run'
import { CheckedImage, LabelCheck } from '../../../shared/ui/labels/LabelCheck'
import { PhotoTimeField, WeatherSettings } from '../../../shared/ui/weather/WeatherSettings'
import { RunCard } from '../../../shared/ui/run/RunCard'
import { useEstimate } from '../../../shared/ui/run/useRunTiming'
import type { RunTiming } from '../../../shared/lib/runTiming'
import type { Toasts } from '../../../shared/ui/toast/toasts'
import '../single.css'

// Generate one image. One Before & after card holds the photo (chosen or dropped on the card)
// with its optional labels, and the After frame: a placeholder, the run's progress, then the
// result with the check's boxes. Under it the label check and "How it was made", which shows
// from the click and fills in step by step, so nothing above it moves during a run.
// `header` is the shared top bar.
// onSendToReview: the app hands the run to the review queue (features never import each other).
// handedPhoto: a photo dropped on the landing page; it becomes the photo unless a run is going.
// A run that ends while another tab is shown says so in a toast; onShow brings this view back.
export function SingleView({
  header,
  timing,
  toasts,
  active = true,
  onShow,
  onOpenReview,
  onSendToReview,
  onStatus,
  handedPhoto = null,
}: {
  header: ReactNode
  timing: RunTiming // shared with batch: every finished run improves the estimate
  toasts?: Toasts
  active?: boolean // this view is the one shown
  onShow?: () => void
  onOpenReview?: () => void
  onSendToReview: (run: FinishedRun, requested?: boolean) => void
  onStatus?: (status: string | null) => void // shown next to the tab while a run goes
  handedPhoto?: HandedPhoto | null
}) {
  const { t } = useTranslation()
  const [file, setFile] = useState<File | null>(null)
  const [preview, setPreview] = useState<string | null>(null)
  const [photoSize, setPhotoSize] = useState<{ w: number; h: number } | null>(null)
  const [weather, setWeather] = useState<Weather>(START_WEATHER)
  const [useDiffusion, setUseDiffusion] = useState(false)
  const labelsInput = useLabels('boxes', file ? [file.name] : [], toasts) // pasted boxes or a labels file
  // the shown result with what it was made from (for "Send to review")
  const [finished, setFinished] = useState<FinishedRun | null>(null)
  const result = finished?.result ?? null
  const resultWeather = finished?.weather ?? null
  const [sentFor, setSentFor] = useState<FinishedRun | null>(null)
  // this result is in the review queue (not before any result: both are null then)
  const sent = finished !== null && sentFor === finished
  // the image and its run record share one name: {stem}_{weather id}_s{seed}
  const outName = finished ? outputName(finished.file.name, lookOf(finished.weather).id, finished.weather.seed) : null
  const photoLabels = (file && labelsInput.labels.forPhoto(file.name)) || []
  const [pointed, setPointed] = useState<number | null>(null) // the label pointed at, on the photo or in the text
  const [runBoxes, setRunBoxes] = useState({ boxes: 0, labels: 0 }) // for the step cards
  const [runs, setRuns] = useState(0) // finished runs: each new result wipes in
  const [error, setError] = useState<string | null>(null)
  const [busy, setBusy] = useState(false)
  // what the server found on the photo; hidden while a new run goes
  const source = !busy ? (result?.source ?? null) : null
  // the result's check, drawn on the photo too so the two pictures can be compared: a label (or,
  // without labels, an object found on the photo) is green when the result keeps it, red when lost
  const check = busy ? null : result?.verification
  const checked = (k: number) => {
    if (check?.label_source !== 'labels') return undefined
    const o = check.objects.find(({ index }) => index === k)
    return o && String(o.box) === String(photoLabels[k]?.box) ? o : undefined // not a label changed since
  }
  const seen = check?.label_source === 'detector' ? check.objects : []
  const notClearId = useId()
  // the job of the current run, kept after it is done for "How it was made"
  const [job, setJob] = useState<Job | null>(null)
  const [legacy, setLegacy] = useState(false) // the server has no job API, so no steps
  const cardRef = useRef<HTMLElement>(null)
  // read when a run ends, so a run that ends on another tab can say so
  const activeRef = useRef(active)
  // a layout effect: set as the tab switches, before a run can end
  useLayoutEffect(() => {
    activeRef.current = active
  }, [active])

  // a new result shows in the After frame: bring the card into view. With "How it was made" open
  // the page follows its steps first (user's choice), so the jump waits until the run details
  // have come in (onShown below); closed, it jumps at once.
  const jumpPending = useRef(false)
  const jumpToResult = () => cardRef.current?.scrollIntoView?.({ block: 'nearest', behavior: 'smooth' })
  useEffect(() => {
    if (!result) return
    if (cardRef.current?.parentElement?.querySelector('.how-made[open]')) jumpPending.current = true
    else cardRef.current?.scrollIntoView?.({ block: 'nearest', behavior: 'smooth' })
  }, [result])
  // the result's own animations (the wipe, the boxes, the check's ring) played while the page was
  // down at the steps, so they play again once the jump has brought the card back into view
  const [replays, setReplays] = useState(0)
  const onStepsShown = () => {
    if (!jumpPending.current) return
    jumpPending.current = false
    jumpToResult()
    setTimeout(() => setReplays((n) => n + 1), 400)
  }

  // revoke the last preview URL when it changes and on unmount
  useEffect(() => () => void (preview && URL.revokeObjectURL(preview)), [preview])

  const mode: Mode = useDiffusion ? 'diffusion' : 'preview'
  const status = busy ? (legacy ? t('single.status.working') : (stepSummary(job) ?? t('single.status.starting'))) : null
  useEffect(() => onStatus?.(status), [status, onStatus])
  const clearNote = clearDayNote(weather)
  const estimate = useEstimate(timing, mode)
  // the steps of the running job, or of the job that made the shown result; the card stays
  // in place from the click to the result and fills in as the server reports
  const madeBy = job && !legacy && (busy || (result && job.status === 'done' && job.result === result)) ? job : null
  // the After caption: the weather being made, else the shown result's, else the settings
  const shownWeather = (!busy && resultWeather) || weather
  // both frames take the photo's shape, so Before and After line up
  const ratio = { '--ratio': photoSize ? `${photoSize.w} / ${photoSize.h}` : '16 / 9' } as CSSProperties

  function onFile(f: File | null) {
    setFile(f)
    setFinished(null)
    setJob(null)
    setPhotoSize(null)
    setPreview(f ? URL.createObjectURL(f) : null)
  }

  // a photo handed over from the landing page is taken once (a new id = a new hand-over)
  const [takenPhoto, setTakenPhoto] = useState<number | null>(null)
  if (handedPhoto && handedPhoto.id !== takenPhoto) {
    setTakenPhoto(handedPhoto.id)
    if (!busy && isImage(handedPhoto.file)) onFile(handedPhoto.file)
  }

  // a photo, a labels file, or both dropped on the photo card
  const { dragging, dropProps } = useFileDrop((files) => {
    if (busy) return
    const photo = files.find(isImage)
    const json = files.find(isJson)
    if (photo) onFile(photo)
    if (json) void labelsInput.setFile(json)
  })
  const { hovered, hoverProps } = useZoneHover()

  async function run(w: Weather) {
    if (!file) return
    setBusy(true)
    setError(null)
    try {
      const labels = labelsInput.labels.forPhoto(file.name) ?? []
      setRunBoxes({ boxes: labels.length, labels: labels.filter((b) => b.category).length })
      const run = await runGeneration({ file, weather: w, useDiffusion, labels }, (p) => {
        setJob(p.job)
        setLegacy(p.legacy)
      })
      timing.record(mode, run.seconds)
      setFinished(run)
      setRuns((n) => n + 1)
      if (!activeRef.current)
        toasts?.show({
          title: t('single.toast.ready', { weather: describeWeather(w).label.toLowerCase() }),
          body: t('single.toast.readyBody', { file: file.name, seconds: Math.round(run.seconds) }),
          action: onShow && { label: t('common.show'), run: onShow },
        })
    } catch (e) {
      setError(failureText(e))
      setJob(null)
      if (!activeRef.current)
        toasts?.show({
          tone: 'error',
          title: t('single.toast.failed'),
          body: failureText(e),
          action: onShow && { label: t('common.show'), run: onShow },
        })
    } finally {
      setBusy(false)
    }
  }

  function sendToReview() {
    if (!finished) return
    onSendToReview(finished, true)
    setSentFor(finished)
    toasts?.show({
      title: t('single.toast.sent'),
      body: `${finished.file.name} · ${describeWeather(finished.weather).label}`,
      action: onOpenReview && { label: t('common.openReview'), run: onOpenReview },
    })
  }

  function anotherSeed() {
    const w = { ...weather, seed: weather.seed + 1 }
    setWeather(w)
    void run(w)
  }

  return (
    <>
      <main className="main">
        {header}


        <section
          ref={cardRef}
          className={`card compare before-after${dragging ? ' dragging' : ''}`}
          aria-label={t('single.beforeAfter')}
          style={ratio}
          {...dropProps}
        >
          {result && !busy && (
            <DownloadLink
              className="corner-arrow"
              image={result.image}
              name={outName ?? 'weathergen'}
              label={t('single.download')}
            />
          )}
          <div className="card-head">
            <h3>{t('single.beforeAfter')}</h3>
            {(photoLabels.length > 0 || (result?.verification && !busy)) && (
              <p className="legend">
                {photoLabels.length > 0 && <span className="yours">{t('single.legend.yours')}</span>}
                {result?.verification && !busy && (
                  <>
                    <span className="kept">{t('single.legend.kept')}</span>
                    <span className="lost">{t('single.legend.lost')}</span>
                    <span className="invented" title={t('single.legend.newTitle')}>
                      {t('single.legend.new')}
                    </span>
                  </>
                )}
              </p>
            )}
          </div>
          <div className="pair">
            <figure className="before">
              <input
                id="photo-input"
                className="visually-hidden"
                type="file"
                accept="image/*"
                aria-label={t('single.photo')}
                disabled={busy}
                onChange={(e) => onFile(e.target.files?.[0] ?? null)}
              />
              {preview ? (
                <div className="frame photo-frame">
                  <img
                    src={preview}
                    alt={t('single.originalAlt')}
                    onLoad={(e) => setPhotoSize({ w: e.currentTarget.naturalWidth, h: e.currentTarget.naturalHeight })}
                  />
                  {/* the labels, as soon as there are any: the check runs only after Generate */}
                  {photoSize && photoLabels.length + seen.length > 0 && (
                    <svg
                      className="overlay"
                      viewBox={`0 0 ${photoSize.w} ${photoSize.h}`}
                      preserveAspectRatio="xMidYMid slice"
                      role="img"
                      aria-label={
                        photoLabels.length > 0
                          ? t('single.overlay.labels', { count: photoLabels.length })
                          : t('single.overlay.objects', { count: seen.length })
                      }
                    >
                      {seen.map(({ index, box: [x1, y1, x2, y2], category, kept }) => (
                        <rect key={`o${index}`} className={kept ? 'kept' : 'lost'} x={x1} y={y1} width={x2 - x1} height={y2 - y1}>
                          <title>{t(kept ? 'single.box.kept' : 'single.box.lost', { category })}</title>
                        </rect>
                      ))}
                      {photoLabels.map(({ box: [x1, y1, x2, y2], category }, k) => (
                        <rect
                          key={k}
                          className={`yours${checked(k) ? (checked(k)!.kept ? ' kept' : ' lost') : ''}${pointed === k ? ' lit' : ''}`}
                          x={x1}
                          y={y1}
                          width={x2 - x1}
                          height={y2 - y1}
                          onPointerEnter={() => setPointed(k)}
                          onPointerLeave={() => setPointed(null)}
                        >
                          {category && <title>{category}</title>}
                        </rect>
                      ))}
                    </svg>
                  )}
                  {!busy && (
                    <label className="change-photo" htmlFor="photo-input">
                      {t('single.changePhoto')}
                    </label>
                  )}
                </div>
              ) : (
                <label
                  className={`frame empty pick drop-zone${dragging ? ' over' : hovered ? ' hovered' : ''}`}
                  htmlFor="photo-input"
                  {...hoverProps}
                >
                  {/* the batch zone's look; the whole zone opens the picker, so the button is
                      only its look (a <span>) */}
                  <Mascot size={56} grin={dragging || hovered} />
                  <b>{dragging ? t('single.drop.letGo') : t('single.drop.prompt')}</b>
                  <span>{t('single.drop.or')}</span>
                  <span className="secondary choose-files" aria-hidden="true">
                    {t('single.drop.choose')}
                  </span>
                  <small>{t('single.drop.hint')}</small>
                </label>
              )}
              <figcaption>
                <b>{t('single.before')}</b>
                {file ? (
                  <span className="file-name">
                    {' '}
                    · {file.name}
                    {photoSize && ` · ${photoSize.w} × ${photoSize.h}`}
                  </span>
                ) : (
                  <span className="file-name"> · {t('single.yourPhoto')}</span>
                )}
              </figcaption>
            </figure>

            <figure className="after" aria-label={t('single.result')} role="region">
              {busy ? (
                <RunningFrame
                  className="frame"
                  job={job}
                  source={preview}
                  estimate={Math.max(1, Math.round(estimate.seconds))}
                  legacy={legacy}
                />
              ) : result ? (
                // keyed by the run, so each new result wipes in and its boxes pop in
                <div key={`${runs}-${replays}`} className="frame result-in">
                  <CheckedImage src={`data:image/jpeg;base64,${result.image}`} verification={result.verification} />
                </div>
              ) : (
                <div className="frame empty after-empty">
                  <DriftingClouds />
                  {/* spinner board E: the cloud bobs while the weather around it changes */}
                  <MascotLoader size={84} />
                  <span>{t('single.yourPicture', { weather: describeWeather(weather).label.toLowerCase() })}</span>
                </div>
              )}
              <figcaption>
                <b>{t('single.after')}</b>
                <span className="file-name">
                  {' '}
                  ·{' '}
                  {t('single.afterCaption', {
                    weather: busy ? `${weatherVerb(weather)}…` : describeWeather(shownWeather).label,
                    seed: shownWeather.seed,
                  })}
                </span>
              </figcaption>
            </figure>
          </div>
          <LabelsInput
            state={labelsInput}
            photos={file ? [file] : []}
            link={{ index: pointed, onIndex: setPointed }}
            lead={
              file && (
                <>
                  <PhotoTimeField
                    value={weather.source_timeofday}
                    onChange={(source_timeofday) => setWeather({ ...weather, source_timeofday })}
                    disabled={busy}
                    detected={source && resultWeather?.source_timeofday === 'auto' ? describeSource({ ...source, weather: null }) : null}
                  />
                  {source?.not_clear && (
                    // the generator expects a clear photo: say so only when it is not
                    <HoverTip
                      id={notClearId}
                      className="not-clear"
                      label={t('single.notClear.label', { weather: sourceWeatherName(source.weather ?? '') })}
                    >
                      {t('single.notClear.tip', { weather: sourceWeatherName(source.weather ?? '') })}
                    </HoverTip>
                  )}
                </>
              )
            }
          />
          {/* with a photo shown there is no drop zone left: the whole card says it */}
          {dragging && preview && <DropHint>{t('single.drop.card')}</DropHint>}
        </section>

        {(result || busy) && (
          // while a run goes the card waits for the new check, with the same buttons (off),
          // so it keeps its place and size
          <LabelCheck
            key={replays}
            verification={busy ? null : result?.verification}
            error={busy ? null : result?.verification_error}
            title={busy ? t('common.labelCheck') : undefined}
            waiting={busy}
            celebrate
            actions={
              <>
                <button type="button" className="secondary" onClick={anotherSeed} disabled={busy}>
                  {t('single.anotherSeed')}
                </button>
                <button
                  type="button"
                  className="secondary"
                  onClick={sendToReview}
                  disabled={busy || sent}
                >
                  {sent ? t('single.inQueue') : t('single.sendToReview')}
                </button>
              </>
            }
          />
        )}

        {madeBy && (
          <HowItWasMade
            job={madeBy}
            weather={busy ? weather : (resultWeather ?? undefined)}
            boxes={runBoxes.boxes}
            labels={runBoxes.labels}
            source={preview}
            record={!busy && result && outName ? { meta: result.meta ?? {}, name: outName } : null}
            follow
            onShown={onStepsShown}
          />
        )}
      </main>

      <aside className="settings" aria-label={t('single.settings')}>
        <fieldset className="settings-lock" disabled={busy}>
          <WeatherSettings name="single" weather={weather} onChange={setWeather} />

          <RunCard
            label={t('single.run')}
            useDiffusion={useDiffusion}
            onUseDiffusion={setUseDiffusion}
            estimate={estimate}
            seed={weather.seed}
            onSeed={(seed) => setWeather({ ...weather, seed })}
          >
            {(eta, etaId) => (
              <>
                {clearNote && <p className={`hint${clearNote.warn ? ' warn' : ''}`}>{clearNote.text}</p>}
                <button
                  type="button"
                  className="primary"
                  aria-describedby={busy ? undefined : etaId}
                  onClick={() => run(weather)}
                  disabled={!file || busy || labelsInput.labels.error !== null}
                >
                  {busy ? t('single.generating') : <>{t('single.generate')} {eta}</>}
                </button>
                {error && (
                  <p role="alert" className="error">
                    {error}
                  </p>
                )}
              </>
            )}
          </RunCard>
        </fieldset>
      </aside>
    </>
  )
}
