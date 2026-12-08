import { useEffect, useRef, useState, type ReactNode } from 'react'
import type { Job, Weather } from '../../../shared/api/client'
import { isImage, isJson, useFileDrop } from '../../../shared/ui/useFileDrop'
import { ArrowIcon, Mascot } from '../../../shared/ui/icons'
import { useLabels } from '../../../shared/ui/labels/useLabels'
import { LabelsInput } from '../../../shared/ui/labels/LabelsInput'
import {
  START_WEATHER,
  clearDayNote,
  describeSource,
  describeWeather,
  weatherVerb,
  type Mode,
} from '../../../shared/lib/presets'
import { ProcessingView, StepGrid } from './Processing'
import { failureText, runGeneration, type FinishedRun } from '../../../shared/api/run'
import { CheckedImage, LabelCheck } from '../../../shared/ui/labels/LabelCheck'
import { WeatherSettings } from '../../../shared/ui/weather/WeatherSettings'
import { RunCard } from '../../../shared/ui/run/RunCard'
import { useEstimate } from '../../../shared/ui/run/useRunTiming'
import type { RunTiming } from '../../../shared/lib/runTiming'
import '../single.css'

// Generate one image: the photo and its optional labels (chosen or dropped on the photo card),
// the weather and time of day, the step-by-step view while it runs, then the result with the
// label check and how it was made. `header` is the shared top bar.
// onSendToReview: the app hands the run to the review queue (features never import each other).
export function SingleView({
  header,
  timing,
  onSendToReview,
}: {
  header: ReactNode
  timing: RunTiming // shared with batch: every finished run improves the estimate
  onSendToReview: (run: FinishedRun, requested?: boolean) => void
}) {
  const [file, setFile] = useState<File | null>(null)
  const [preview, setPreview] = useState<string | null>(null)
  const [photoSize, setPhotoSize] = useState<{ w: number; h: number } | null>(null)
  const [weather, setWeather] = useState<Weather>(START_WEATHER)
  const [useDiffusion, setUseDiffusion] = useState(false)
  const labelsInput = useLabels('boxes') // a labels file or pasted boxes
  // the shown result with what it was made from (for "Send to review")
  const [finished, setFinished] = useState<FinishedRun | null>(null)
  const result = finished?.result ?? null
  const resultWeather = finished?.weather ?? null
  const [sentFor, setSentFor] = useState<FinishedRun | null>(null)
  const [runBoxes, setRunBoxes] = useState({ boxes: 0, labels: 0 }) // for the processing view
  const [error, setError] = useState<string | null>(null)
  const [busy, setBusy] = useState(false)
  // the job of the current run, kept after it is done for "How it was made"
  const [job, setJob] = useState<Job | null>(null)
  const [legacy, setLegacy] = useState(false) // the server has no job API, so no steps
  const resultRef = useRef<HTMLElement>(null)

  // a new result comes in under the photo card: bring it into view
  useEffect(() => {
    if (result) resultRef.current?.scrollIntoView?.({ block: 'start', behavior: 'smooth' })
  }, [result])

  // revoke the last preview URL when it changes and on unmount
  useEffect(() => () => void (preview && URL.revokeObjectURL(preview)), [preview])

  const mode: Mode = useDiffusion ? 'diffusion' : 'preview'
  const clearNote = clearDayNote(weather)
  const estimate = useEstimate(timing, mode)
  // the step-by-step view from the click to the result
  const processing = busy && job !== null
  const madeBy = !busy && result && job?.status === 'done' && job.result === result ? job : null

  function onFile(f: File | null) {
    setFile(f)
    setFinished(null)
    setJob(null)
    setPhotoSize(null)
    setPreview(f ? URL.createObjectURL(f) : null)
  }

  // a photo, a labels file, or both dropped on the photo card
  const { dragging, dropProps } = useFileDrop((files) => {
    if (busy) return
    const photo = files.find(isImage)
    const json = files.find(isJson)
    if (photo) onFile(photo)
    if (json) void labelsInput.setFile(json)
  })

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
    } catch (e) {
      setError(failureText(e))
      setJob(null)
    } finally {
      setBusy(false)
    }
  }

  function sendToReview() {
    if (!finished) return
    onSendToReview(finished, true)
    setSentFor(finished)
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

        {processing && job ? (
          <ProcessingView
            job={job}
            title={weatherVerb(weather)}
            weather={weather}
            boxes={runBoxes.boxes}
            labels={runBoxes.labels}
            estimate={Math.max(1, Math.round(estimate.seconds))}
            legacy={legacy}
            source={preview}
          />
        ) : (
          <>
            <div className="hello">
              <h2>Hi! What's the weather?</h2>
              <Mascot size={64} />
              <p className="bubble">
                Drop a clear-day photo, pick a weather, and I'll check <b>every label</b> on the result.
              </p>
            </div>

            <section
              className={`card compare single-import${dragging ? ' dragging' : ''}`}
              aria-label="Photo and labels"
              {...dropProps}
            >
              <div className="card-head">
                <h3>Photo and labels</h3>
              </div>
              <figure className="before">
                <input
                  id="photo-input"
                  className="visually-hidden"
                  type="file"
                  accept="image/*"
                  aria-label="Photo"
                  onChange={(e) => onFile(e.target.files?.[0] ?? null)}
                />
                {preview ? (
                  <div className="photo-frame">
                    <img
                      src={preview}
                      alt="original"
                      onLoad={(e) => setPhotoSize({ w: e.currentTarget.naturalWidth, h: e.currentTarget.naturalHeight })}
                    />
                    <label className="change-photo" htmlFor="photo-input">
                      Change photo
                    </label>
                  </div>
                ) : (
                  <label className="empty pick import-drop" htmlFor="photo-input">
                    <Mascot size={56} />
                    <b>Drop a clear-day photo here</b>
                    <span>or click to choose one</span>
                  </label>
                )}
                {file && (
                  <figcaption>
                    {file.name}
                    {photoSize && <span className="file-name"> · {photoSize.w} × {photoSize.h}</span>}
                  </figcaption>
                )}
              </figure>
              <LabelsInput state={labelsInput} photos={file ? [file] : []} />
              {dragging && (
                <div className="drop-hint" aria-hidden="true">
                  Drop a photo or a BDD labels file
                </div>
              )}
            </section>

            {result && (
              <section ref={resultRef} className="card compare result-card" aria-label="Result">
                <a
                  className="corner-arrow"
                  href={`data:image/jpeg;base64,${result.image}`}
                  download="weathergen.jpg"
                  aria-label="Download the result"
                >
                  <ArrowIcon />
                </a>
                <div className="card-head">
                  <h3>
                    Result
                    {resultWeather && (
                      <span className="file-name">
                        {' '}
                        · {describeWeather(resultWeather).label} · seed {resultWeather.seed}
                      </span>
                    )}
                  </h3>
                  {result.verification && (
                    <p className="legend">
                      <span className="kept">kept</span>
                      <span className="lost">lost</span>
                      <span className="invented">new, no label</span>
                    </p>
                  )}
                </div>
                <CheckedImage src={`data:image/jpeg;base64,${result.image}`} verification={result.verification} />
                {result.source && (
                  <p className={`source-note${result.source.not_clear ? ' warn' : ''}`}>
                    Original photo: <b>{describeSource(result.source)}</b>
                    {result.source.method === 'clip' ? ' (detected by CLIP)' : ' (guessed from brightness)'}
                    {result.source.not_clear &&
                      `. The generator expects a clear photo, so the ${result.source.weather} look may be doubled.`}
                  </p>
                )}
              </section>
            )}

            {result && (
              <LabelCheck
                verification={result.verification}
                error={result.verification_error}
                actions={
                  <>
                    <button type="button" className="secondary" onClick={anotherSeed} disabled={busy}>
                      Try another seed
                    </button>
                    <button
                      type="button"
                      className="secondary"
                      onClick={sendToReview}
                      disabled={busy || sentFor === finished}
                    >
                      {sentFor === finished ? 'In the review queue' : 'Send to review'}
                    </button>
                    <details className="meta">
                      <summary>Metadata</summary>
                      <pre>{JSON.stringify(result.meta, null, 2)}</pre>
                    </details>
                  </>
                }
              />
            )}

            {madeBy && (
              <details className="card how-made" open>
                <summary>
                  How it was made <span>· {Math.max(1, Math.round(madeBy.elapsed_s))} s on the server</span>
                </summary>
                <StepGrid
                  job={madeBy}
                  weather={resultWeather ?? undefined}
                  boxes={runBoxes.boxes}
                  labels={runBoxes.labels}
                />
              </details>
            )}
          </>
        )}
      </main>

      <aside className="settings" aria-label="Settings for this run">
        <fieldset className="settings-lock" disabled={busy}>
          <WeatherSettings name="single" weather={weather} onChange={setWeather} />

          <RunCard label="Run" useDiffusion={useDiffusion} onUseDiffusion={setUseDiffusion} estimate={estimate}>
            {clearNote && <p className={`hint${clearNote.warn ? ' warn' : ''}`}>{clearNote.text}</p>}
            <button type="button" className="primary" onClick={() => run(weather)} disabled={!file || busy || labelsInput.labels.error !== null}>
              {busy ? 'Generating…' : 'Generate'}
            </button>
            {error && (
              <p role="alert" className="error">
                {error}
              </p>
            )}
          </RunCard>
        </fieldset>
      </aside>
    </>
  )
}
