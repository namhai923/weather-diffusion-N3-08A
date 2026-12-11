import { useEffect, useRef, type CSSProperties, type ReactNode } from 'react'
import type { Job, JobStep, JobStepId, Verification, Weather } from '../../api/client'
import { describeSource, describeWeather } from '../../lib/presets'
import { DecisionBadge, Ring } from '../labels/LabelCheck'
import { WeatherSpinner } from '../spinner/Spinner'
import { stepSummary } from '../../api/run'
import { useCountUp } from '../motion/useCountUp'
import { prefersMotion } from '../motion/prefersMotion'
import { RunDetails, type RunRecord } from './RunDetails'
import { useArrived, useStagedJob } from './stepMotion'
import './StepGrid.css'

const jpeg = (b64: string) => `data:image/jpeg;base64,${b64}`

function Check() {
  return (
    <svg width={14} height={14} viewBox="0 0 14 14" aria-hidden="true" fill="none" stroke="#fff" strokeWidth={2.5} strokeLinecap="round" strokeLinejoin="round">
      <path d="M3 7l3 3 5-6" />
    </svg>
  )
}

const STATE_TEXT = { done: 'done', running: 'running', waiting: 'waiting', skipped: 'skipped' } as const

// What each step is doing while it runs (shown under the spinner in its card).
const DOING: Record<JobStepId, string> = {
  source: 'Looking at your photo',
  depth: 'Measuring how far everything is',
  scene: 'Finding sky, road and cars',
  controls: 'Tracing the outlines',
  prompt: 'Writing the prompt',
  diffusion: 'Starting the model',
  physics: 'Adding rain, snow and fog',
  details: 'Bringing back edges and signs',
  check: 'Looking for every label again',
}

const SLOW = { details: 900 } // ms a phase: time for its close-up

type Precip = 'rain' | 'snow' | 'fog' | null

// The weather the physics layer adds: names its card and picks the burst that passes over its
// picture when it comes in (H7).
function precipOf(w: Weather | undefined): Precip {
  if (!w) return null
  if (w.snow >= 25) return 'snow'
  if (w.precipitation >= 25) return 'rain'
  if (w.fog_density >= 25) return 'fog'
  return null
}

const PHYSICS_LABEL = { rain: 'Rain on top', snow: 'Snow on top', fog: 'Fog on top' } as const

// How a step's picture comes in when it arrives while you watch (H4): the depth map is scanned
// top to bottom, the scene colours spread out from the road, the edges are traced left to right,
// the weather picture develops like a print.
type Arrival = 'scan' | 'spread' | 'trace' | 'develop'

// Output area of a step: its picture when done, the weather spinner while it runs, an empty
// frame while it waits.
function Output({
  step,
  src,
  alt,
  jobKey,
  arrival,
  className = '',
  short = false,
  style,
}: {
  step: JobStep
  src?: string | null
  alt: string
  jobKey: string
  arrival?: Arrival
  className?: string
  short?: boolean
  style?: CSSProperties
}) {
  const arrived = useArrived(!!src, jobKey)
  if (src)
    return (
      <img
        className={`step-img ${className}${arrived && arrival ? ` arrive-${arrival}` : ''}`}
        src={jpeg(src)}
        alt={alt}
        style={style}
      />
    )
  if (step.state === 'running') return <StepLoading step={step} short={short} />
  return <div className={`step-img empty-img${short ? ' short' : ''}`} />
}

function StepLoading({ step, short = false }: { step: JobStep; short?: boolean }) {
  return (
    <div className={`step-img step-loading${short ? ' short' : ''}`} role="status">
      <WeatherSpinner />
      <span>{DOING[step.id]}…</span>
    </div>
  )
}

function StepCard({
  step,
  number,
  jobKey,
  label,
  tech,
  className = '',
  children,
  note,
}: {
  step: JobStep
  number: number
  jobKey: string
  label?: string
  tech?: string // the tool behind the step, a small grey tag at the card's foot for those who want it
  className?: string
  children?: ReactNode
  note?: ReactNode
}) {
  const title = label ?? step.label
  // H2: a step that finishes while you watch pops its dot green and draws its check mark
  const justDone = useArrived(step.state === 'done', jobKey)
  return (
    <section
      className={`step-card ${step.state} ${className}`}
      data-step={step.id}
      aria-label={`${title}, ${STATE_TEXT[step.state]}`}
    >
      <p className="step-title">
        <span className={`step-dot${justDone ? ' just-done' : ''}`} aria-hidden="true">
          {step.state === 'done' ? <Check /> : step.state === 'skipped' ? '–' : number}
        </span>
        {step.state === 'done' && <span className="step-number">{number} · </span>}
        {title}
      </p>
      {children}
      {note && <p className="step-note">{note}</p>}
      {tech && <p className="step-tech">{tech}</p>}
    </section>
  )
}

// A step's time, only when it took long enough to matter (T1: no "<1 s" on every card).
const seconds = (s: number | null) => (s === null || s < 2 ? '' : ` · ${s.toFixed(1)} s`)

const plural = (n: number, word: string, many = `${word}s`) => `${n} ${n === 1 ? word : many}`

// Where the weather goes, for the scene card's note.
const LANDS = { rain: 'rain lands on road and cars', snow: 'snow settles on road and roofs', fog: 'fog thickens in the distance' } as const

const capitalise = (s: string) => s.charAt(0).toUpperCase() + s.slice(1)

const SEGMENT_KEYS = [
  ['sky', 'sky'],
  ['road', 'road'],
  ['ground', 'ground'],
  ['vehicle', 'cars'],
  ['light', 'street lights'],
] as const

// The job's steps by id (only those the server sent; an older server may leave some out),
// and the ones that count towards "Step N of M".
function jobSteps(job: Job) {
  const steps: Partial<Record<JobStepId, JobStep>> = Object.fromEntries(job.steps.map((s) => [s.id, s]))
  return { steps, counted: job.steps.filter((s) => s.state !== 'skipped') }
}

// The prompt's phrases (H5: they pop in in the order the model reads them when the prompt comes
// in while you watch; phrases cut to fit 77 tokens get a strike drawn through).
export function PromptChips({ prompt, arrived }: { prompt: { text: string; dropped: string[] }; arrived: boolean }) {
  const phrases = prompt.text.split(/,\s*/).filter(Boolean)
  return (
    <ul className={`chips${arrived ? ' arrive' : ''}`} aria-label="Prompt phrases">
      {phrases.map((p, i) => (
        <li key={p} style={{ '--i': i } as CSSProperties}>
          {p}
        </li>
      ))}
      {prompt.dropped.map((p, i) => (
        <li key={`x${p}`} className="dropped" title="cut to fit CLIP's 77 tokens" style={{ '--i': phrases.length + i } as CSSProperties}>
          {p}
        </li>
      ))}
    </ul>
  )
}

// P1: the prompt's numbers in words: how much the model may change (img2img strength) and how
// hard it holds on to the photo (the Canny, Depth and Tile ControlNet scales), as 0-100 meters.
// The exact numbers are in Run details' .json.
const HOLDS = ['Keep shapes', 'Keep layout', 'Keep colours'] as const

function PromptMeters({ strength, scales }: { strength: number; scales: number[] | null }) {
  const rows: [string, number, boolean][] = [['Change', strength, false], ...(scales ?? []).slice(0, 3).map((s, i) => [HOLDS[i], s, true] as [string, number, boolean])]
  return (
    <dl className="prompt-meters">
      {rows.map(([name, v, hold]) => {
        const pct = Math.round(Math.min(1, Math.max(0, v)) * 100)
        return (
          <div key={name}>
            <dt>{name}</dt>
            <dd>
              <span className={`meter${hold ? ' hold' : ''}`} aria-hidden="true">
                <i style={{ width: `${pct}%` }} />
              </span>
              {pct}%
            </dd>
          </div>
        )
      })}
    </dl>
  )
}

// K1: what the label check decided, small: the kept ring, the badge, objects found again and the
// weather score (the full card with its reasons is the label check above the steps).
function CheckVerdict({ v }: { v: Verification }) {
  const target = v.target_text?.replace(/^a (photo of )?(a )?street (in |at |on |with )?/i, '') ?? null
  return (
    <div className="check-verdict">
      <Ring kept={v.kept} total={v.gt_boxes} decision={v.decision} small />
      <div>
        <DecisionBadge decision={v.decision} />
        <p>{v.gt_boxes > 0 ? `${v.kept} of ${plural(v.gt_boxes, 'object')} found again` : 'Nothing to compare'}</p>
        {v.weather_ok !== null && (
          <p>
            weather <span className={v.weather_ok ? 'ok' : 'off'}>{v.weather_ok ? '✓' : '✗'}</span>
            {target && ` ${target}`}
          </p>
        )}
      </div>
    </div>
  )
}

// H6: the step count runs up between polls instead of jumping; the preview comes into focus as
// the steps go (blur and colour follow --f, the share of steps done).
function DiffusionProgress({ step, steps }: { step: number; steps: number }) {
  const shown = useCountUp(step, 600, 'last')
  return (
    <>
      <p className="big">
        {shown} <span>of {steps || '…'} steps</span>
      </p>
      <div className="bar small" aria-hidden="true">
        <span style={{ width: `${(step / Math.max(1, steps)) * 100}%` }} />
      </div>
    </>
  )
}

// The physics card's picture; H7: when it comes in while you watch, a short burst of its weather
// (rain streaks, snow, a fog bank) passes over it.
function PhysicsOutput({ step, src, precip, jobKey }: { step: JobStep; src?: string | null; precip: Precip; jobKey: string }) {
  const arrived = useArrived(!!src, jobKey)
  return (
    <div className="lands">
      <Output step={step} src={src} jobKey={jobKey} arrival="develop" alt="The picture with the weather on" />
      {arrived && precip && <span className={`weather-burst burst-${precip}`} aria-hidden="true" />}
    </div>
  )
}

// The details card's picture: a close-up of the spot the step changed most, since the whole
// picture looks like the weather card's. When it comes in while you watch, the picture zooms into
// that spot as it was, then a line wipes it sharp. No close-up (nothing to see, an older
// server): the whole picture.
function DetailsOutput({ step, art, jobKey }: { step: JobStep; art: Job['artifacts']; jobKey: string }) {
  const zoom = art.details_zoom
  const arrived = useArrived(!!zoom, jobKey)
  if (!zoom)
    return <Output step={step} src={art.details} jobKey={jobKey} arrival="develop" alt="The final picture, its details restored" />
  const [x, y, w] = zoom.at
  const whole = art.physics ?? art.details
  return (
    <div className="closeup">
      <img className="step-img" src={jpeg(zoom.after)} alt="A close-up of the final picture, its details restored" />
      {arrived && (
        <span className="closeup-in" aria-hidden="true" style={{ '--x': x, '--y': y, '--s': 1 / w } as CSSProperties}>
          <img className="closeup-before" src={jpeg(zoom.before)} alt="" />
          <i />
          {whole && <img className="closeup-whole" src={jpeg(whole)} alt="" />}
        </span>
      )}
    </div>
  )
}

// One card per pipeline step, each showing its own output (depth map, what segmentation
// found, Canny edges, the prompt, the diffusion preview, the picture with the weather on),
// with the weather spinner on the step that is running. Also shown, finished, under the result.
// The cards are the design board; which steps exist, their labels and states come from the
// server, so a step it does not send has no card. A finished run ends with its "Run details".
export function StepGrid({
  job,
  weather,
  boxes = 0,
  labels = 0,
  source = null,
  record = null,
  follow = false,
  onShown,
}: {
  job: Job
  weather?: Weather
  boxes?: number
  labels?: number
  source?: string | null // the input photo; the grid then starts with it
  record?: RunRecord | null // the finished run's record: a "Run details" card closes the grid
  // follow: while its disclosure is open the page follows the running step, then the run details;
  // onShown is called once the run details have come in (after their animation)
  follow?: boolean
  onShown?: () => void
}) {
  const { steps, counted } = jobSteps(job)
  const { depth, scene, controls, prompt: promptStep, diffusion: diffusionStep, physics, details, check } = steps
  const diffusion = job.diffusion
  const art = job.artifacts
  const prompt = art.prompt
  const look = art.source
  const verification = job.result?.verification ?? null
  const holds = boxes > 0 ? `${plural(boxes, 'label box', 'label boxes')} held still` : 'No label boxes to hold still'
  const number = (id: JobStepId) => counted.findIndex((s) => s.id === id) + 1
  const workSize = prompt?.work_size ? `${prompt.work_size[0]} × ${prompt.work_size[1]}` : null
  const precip = precipOf(weather)
  const key = job.id
  const promptArrived = useArrived(!!prompt, key)
  const showRecord = !!record && job.status === 'done'
  const recordArrived = useArrived(showRecord, key)

  const grid = useRef<HTMLDivElement>(null)
  // follow the running step: bring its card into view as it starts (only with the steps open)
  const runningId = job.steps.find((s) => s.state === 'running' && s.id !== 'source')?.id
  useEffect(() => {
    if (!follow || !runningId || !grid.current?.closest('details[open]')) return
    const card = grid.current.querySelector(`[data-step="${runningId}"]`)
    card?.scrollIntoView?.({ block: 'nearest', behavior: prefersMotion() ? 'smooth' : 'auto' })
  }, [follow, runningId])

  return (
      <div ref={grid} className={`step-grid${source ? ' with-input' : ''}`}>
        {source && (
          <section className="step-card done area-input" data-step="input" aria-label="Your photo">
            <p className="step-title">Your photo</p>
            <img className="step-img" src={source} alt="The photo being worked on" />
            <ul className="step-tags" aria-label="About the photo">
              {look ? (
                <li title={look.method === 'clip' ? 'detected by CLIP' : 'guessed from brightness'}>{describeSource(look).replace(', ', ' · ')}</li>
              ) : (
                steps.source?.state === 'running' && <li>looking…</li>
              )}
              <li>{boxes > 0 ? plural(boxes, 'label') : 'no labels'}</li>
            </ul>
          </section>
        )}
        {depth && (
          <StepCard
            step={depth}
            number={number('depth')}
            jobKey={key}
            tech="Depth Anything"
            className="area-depth"
            note={`Near is bright. ${precip === 'fog' ? 'Fog thickens with distance.' : 'Keeps far cars in place.'}${seconds(depth.seconds)}`}
          >
            <Output step={depth} src={art.depth} jobKey={key} arrival="scan" alt="Depth map: near is bright, far is dark" />
          </StepCard>
        )}

        {scene && (
          <StepCard
            step={scene}
            number={number('scene')}
            jobKey={key}
            tech="SegFormer"
            className="area-scene"
            note={
              scene.state === 'done' && !art.segmentation ? (
                'No scene model: colour rules instead'
              ) : scene.state === 'done' ? (
                <>
                  <b>{capitalise(art.scene ?? 'street')}</b> · {precip ? LANDS[precip] : 'sky, road and cars found'}
                  {seconds(scene.seconds)}
                </>
              ) : (
                'Finds sky, road and cars'
              )
            }
          >
            <Output step={scene} src={art.segmentation} jobKey={key} arrival="spread" alt="What segmentation found: sky, road, cars and street lights" />
            {/* the legend keeps its room before the colours are in, so the card does not grow */}
            <ul
              className={`segment-keys${art.segmentation ? '' : ' reserve'}`}
              aria-label={art.segmentation ? 'Colours' : undefined}
              aria-hidden={art.segmentation ? undefined : true}
            >
              {SEGMENT_KEYS.map(([cls, text]) => (
                <li key={cls} className={`seg-${cls}`}>
                  {text}
                </li>
              ))}
            </ul>
          </StepCard>
        )}

        {controls && (
          <StepCard step={controls} number={number('controls')} jobKey={key} tech="Canny" className="area-controls" note={`The shapes the model must keep${seconds(controls.seconds)}`}>
            <Output step={controls} src={art.canny} jobKey={key} arrival="trace" alt="Canny edge map" />
          </StepCard>
        )}

        {promptStep && (
          <StepCard
            step={promptStep}
            number={number('prompt')}
            jobKey={key}
            tech="CLIP text"
            className="area-prompt"
            note={
              <>
                {weather ? (
                  <>
                    From <b>{describeWeather(weather).label}</b>.
                  </>
                ) : (
                  'From your weather.'
                )}
                {prompt && prompt.dropped.length > 0 && ' Struck out = cut, too long for the model.'}
              </>
            }
          >
            {/* one fixed height, empty or filled, so the grid does not grow when the prompt comes */}
            <div className="prompt-body">
              {prompt ? (
                <>
                  <PromptChips prompt={prompt} arrived={promptArrived} />
                  {prompt.strength !== null ? (
                    <PromptMeters strength={prompt.strength} scales={prompt.scales} />
                  ) : (
                    <p className="prompt-preview">Quick preview, no diffusion</p>
                  )}
                </>
              ) : promptStep.state === 'running' ? (
                <StepLoading step={promptStep} short />
              ) : (
                <div className="step-img empty-img short" />
              )}
            </div>
          </StepCard>
        )}

        {diffusionStep &&
          (diffusionStep.state === 'skipped' ? (
            <StepCard
              step={diffusionStep}
              number={0}
              jobKey={key}
              className="area-diffusion skipped-card"
              note="Real diffusion is off: this is the quick physics preview."
            />
          ) : (
            <StepCard step={diffusionStep} number={number('diffusion')} jobKey={key} tech="ControlNet" className="area-diffusion diffusion-card">
              <Output
                step={diffusionStep}
                src={art.preview}
                jobKey={key}
                className="blurry"
                alt="Rough preview of the image being painted"
                style={{ '--f': diffusion ? diffusion.step / Math.max(1, diffusion.steps) : 0 } as CSSProperties}
              />
              {diffusionStep.state === 'done' ? (
                // D1: nothing left to count once done: one line with the steps, size and time
                <div className="diffusion-done">
                  <p>
                    <b>{diffusion ? plural(diffusion.step, 'step') : 'Done'}</b>
                    {workSize && ` at ${workSize}`}
                    {diffusionStep.seconds !== null && (
                      <>
                        {' · '}
                        <b>{diffusionStep.seconds.toFixed(1)} s</b>
                      </>
                    )}
                  </p>
                  <p className="step-note">{holds}</p>
                </div>
              ) : (
                <>
                  <DiffusionProgress step={diffusion ? diffusion.step : 0} steps={diffusion ? diffusion.steps : 0} />
                  <p className="step-note">{holds}</p>
                </>
              )}
            </StepCard>
          ))}

        {physics && (
          <StepCard
            step={physics}
            number={number('physics')}
            jobKey={key}
            label={precip ? PHYSICS_LABEL[precip] : 'Weather on top'}
            tech="physics"
            className="area-physics"
            note={`Drawn on top: nothing moves${seconds(physics.seconds)}`}
          >
            <PhysicsOutput step={physics} src={art.physics} precip={precip} jobKey={key} />
          </StepCard>
        )}

        {details && (
          <StepCard
            step={details}
            number={number('details')}
            jobKey={key}
            tech="OpenCV"
            className="area-details"
            note={`${art.details_zoom ? 'Up close: edges' : 'Edges'} and signs brought back from your photo${seconds(details.seconds)}`}
          >
            <DetailsOutput step={details} art={art} jobKey={key} />
          </StepCard>
        )}

        {check && (
          <StepCard
            step={check}
            number={check.state === 'skipped' ? 0 : number('check')}
            jobKey={key}
            tech={check.state === 'skipped' ? undefined : 'YOLO + CLIP'}
            className="area-check"
            note={check.state === 'skipped' ? 'Not requested' : undefined}
          >
            {check.state === 'skipped' ? null : (
              // as tall as the spinner, so the card keeps its size while the check runs
              <div className="check-body">
                {check.state === 'running' ? (
                  <StepLoading step={check} short />
                ) : check.state === 'done' && verification ? (
                  <CheckVerdict v={verification} />
                ) : check.state === 'done' ? (
                  <p>{job.result?.verification_error ? 'The check failed: see the label check above.' : 'Not checked'}</p>
                ) : (
                  <p>Finds the {labels > 0 ? plural(labels, 'labeled object') : 'objects'} again and checks the weather.</p>
                )}
              </div>
            )}
          </StepCard>
        )}

        {showRecord && <RunDetails record={record} reveal={follow && recordArrived} onShown={onShown} />}
      </div>
  )
}

// T1: the run's time in one place, and where most of it went when one step took most of it
// ("12 s · most of it diffusion (9 s)").
function timeSpent(job: Job): string {
  const total = Math.max(1, Math.round(job.elapsed_s))
  const slowest = job.steps.reduce<JobStep | null>((a, s) => ((s.seconds ?? 0) > (a?.seconds ?? 0) ? s : a), null)
  if (!slowest?.seconds || slowest.seconds < Math.max(2, job.elapsed_s / 2)) return `${total} s on the server`
  return `${total} s · most of it ${slowest.label.toLowerCase()} (${Math.round(slowest.seconds)} s)`
}

// H10: one pip per step on the summary, green when done, the running one pulsing orange, so a
// closed "How it was made" still shows how far the run is.
function StepPips({ job }: { job: Job }) {
  const counted = job.steps.filter((s) => s.state !== 'skipped')
  if (counted.length === 0) return null
  return (
    <span className="step-pips" aria-hidden="true">
      {counted.map((s) => (
        <i key={s.id} className={s.state} />
      ))}
    </span>
  )
}

// "How it was made": the step cards in a disclosure, closed until opened (user's choice), so the
// page stays short. While the job runs the summary says which step it is on and the cards fill
// in; once done it gives the server's time. In batch the same disclosure follows one image to the
// next, so it stays open or closed as the person left it. It opens and closes smoothly and the
// cards rise in as it opens (H11).
export function HowItWasMade({
  job: serverJob,
  weather,
  boxes = 0,
  labels = 0,
  source = null,
  record = null,
  follow = false,
  onShown,
  className = 'card',
}: {
  job: Job
  weather?: Weather
  boxes?: number
  labels?: number
  source?: string | null
  record?: RunRecord | null
  follow?: boolean
  onShown?: () => void
  className?: string
}) {
  // the server's job, its finished steps replayed one at a time so each one can be seen
  const job = useStagedJob(serverJob, undefined, SLOW)
  const running = job.status === 'queued' || job.status === 'running'
  if (!running && job.steps.length === 0) return null // an old job that reported no steps
  return (
    <details className={`how-made smooth ${className}`}>
      <summary>
        How it was made{' '}
        <span>
          · {running ? (stepSummary(job) ?? 'starting') : timeSpent(job)}
        </span>
        <StepPips job={job} />
      </summary>
      {job.steps.length > 0 ? (
        <StepGrid job={job} weather={weather} boxes={boxes} labels={labels} source={source} record={record} follow={follow} onShown={onShown} />
      ) : (
        // the cards to come, shimmering, until the server reports its first step
        <div className="step-skeleton" aria-hidden="true">
          {[0, 1, 2].map((k) => (
            <span key={k}>
              <i />
              <i />
            </span>
          ))}
        </div>
      )}
    </details>
  )
}
