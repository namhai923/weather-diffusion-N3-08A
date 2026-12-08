import type { ReactNode } from 'react'
import type { Job, JobStep, JobStepId, Weather } from '../../../shared/api/client'
import { WeatherSpinner } from '../../../shared/ui/Spinner'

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
  check: 'Looking for every label again',
}

// The physics card names the weather it adds.
function physicsLabel(w: Weather | undefined): string {
  if (!w) return 'Weather on top'
  if (w.snow >= 25) return 'Snow on top'
  if (w.precipitation >= 25) return 'Rain on top'
  if (w.fog_density >= 25) return 'Fog on top'
  return 'Weather on top'
}

// Output area of a step: its picture when done, the weather spinner while it runs, an empty
// frame while it waits.
function Output({
  step,
  src,
  alt,
  className = '',
  short = false,
}: {
  step: JobStep
  src?: string | null
  alt: string
  className?: string
  short?: boolean
}) {
  if (src) return <img className={`step-img ${className}`} src={jpeg(src)} alt={alt} />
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
  label,
  className = '',
  children,
  note,
}: {
  step: JobStep
  number: number
  label?: string
  className?: string
  children?: ReactNode
  note?: ReactNode
}) {
  const title = label ?? step.label
  return (
    <section className={`step-card ${step.state} ${className}`} aria-label={`${title}, ${STATE_TEXT[step.state]}`}>
      <p className="step-title">
        <span className="step-dot" aria-hidden="true">
          {step.state === 'done' ? <Check /> : step.state === 'skipped' ? '–' : number}
        </span>
        {step.state === 'done' && <span className="step-number">{number} · </span>}
        {title}
      </p>
      {children}
      {note && <p className="step-note">{note}</p>}
    </section>
  )
}

const seconds = (s: number | null) => (s === null ? '' : ` · ${s < 1 ? '<1' : s.toFixed(1)} s`)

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

// The generation from the click to the result: the progress card, then one card per pipeline
// step. Before the server reports steps (starting, waiting in line, or an older server without
// the job API: `legacy`) the progress card carries the weather spinner.
export function ProcessingView({
  job,
  title,
  weather,
  boxes = 0,
  labels = 0,
  estimate = null,
  legacy = false,
  source = null,
}: {
  job: Job
  title: string
  source?: string | null // the photo being worked on, shown as the first card
  weather?: Weather
  boxes?: number // label boxes sent (pinned during diffusion)
  labels?: number // of them with a category (checked)
  estimate?: number | null // seconds, before the server gives its own
  legacy?: boolean
}) {
  const { counted } = jobSteps(job)
  const done = counted.filter((s) => s.state === 'done').length
  const running = counted.find((s) => s.state === 'running')
  const diffusion = job.diffusion
  // diffusion counts as a part step while it runs
  const partial = running?.id === 'diffusion' && diffusion ? diffusion.step / Math.max(1, diffusion.steps) : 0
  const percent = Math.round(((done + partial) / Math.max(1, counted.length)) * 100)
  const eta = job.eta_s ?? (job.elapsed_s === 0 ? estimate : null)
  const queued = job.status === 'queued' && job.queue_position !== null

  let heading = 'Finishing up'
  let waiting: string | null = null
  if (legacy) {
    heading = 'Working on it'
    waiting = 'This server is an older version and does not report its steps. The result shows up when it is done.'
  } else if (queued) {
    heading = `Waiting in line · number ${job.queue_position}`
    waiting = 'Another picture is being painted. Yours starts right after.'
  } else if (job.status === 'queued') {
    heading = 'Starting'
    waiting = 'Waking up the server. The first run after a pause takes longer.'
  } else if (running) {
    heading = `Step ${done + 1} of ${counted.length} · ${running.label.toLowerCase()}`
  }

  return (
    <div className="processing">
      <div className="hello">
        <h2>{title}…</h2>
        <p className="bubble">Hang on! I keep the boxes still while I paint.</p>
      </div>

      <section className="card progress-card" aria-label="Progress">
        <div className="progress-head">
          <h3>{heading}</h3>
          <p>
            {eta !== null && <b>≈ {Math.max(1, Math.round(eta))} s left</b>}
            {eta !== null && job.elapsed_s > 0 && ' · '}
            {job.elapsed_s > 0 && `${Math.round(job.elapsed_s)} s so far`}
          </p>
        </div>
        <div
          className="bar"
          role="progressbar"
          aria-label="Generation progress"
          aria-valuemin={0}
          aria-valuemax={100}
          aria-valuenow={percent}
        >
          <span style={{ width: `${percent}%` }} />
        </div>
        {waiting && (
          <div className="step-img step-loading short" role="status">
            <WeatherSpinner />
            <span>{waiting}</span>
          </div>
        )}
      </section>

      {job.steps.length > 0 && <StepGrid job={job} weather={weather} boxes={boxes} labels={labels} source={source} />}
    </div>
  )
}

// One card per pipeline step, each showing its own output (depth map, what segmentation
// found, Canny edges, the prompt, the diffusion preview, the picture with the weather on),
// with the weather spinner on the step that is running. Also shown, finished, under the result.
// The cards are the design board; which steps exist, their labels and states come from the
// server, so a step it does not send has no card.
export function StepGrid({
  job,
  weather,
  boxes = 0,
  labels = 0,
  source = null,
}: {
  job: Job
  weather?: Weather
  boxes?: number
  labels?: number
  source?: string | null // the input photo; the grid then starts with it
}) {
  const { steps, counted } = jobSteps(job)
  const { depth, scene, controls, prompt: promptStep, diffusion: diffusionStep, physics, check } = steps
  const diffusion = job.diffusion
  const art = job.artifacts
  const prompt = art.prompt
  const look = art.source
  const number = (id: JobStepId) => counted.findIndex((s) => s.id === id) + 1
  const workSize = prompt?.work_size ? `${prompt.work_size[0]} × ${prompt.work_size[1]}` : null

  return (
      <div className={`step-grid${source ? ' with-input' : ''}`}>
        {source && (
          <section className="step-card done area-input" aria-label="Your photo">
            <p className="step-title">Your photo</p>
            <img className="step-img" src={source} alt="The photo being worked on" />
            <p className="step-note">
              {look
                ? `looks like ${look.timeofday}${look.weather ? `, ${look.weather}` : ''} (${look.method === 'clip' ? 'CLIP' : 'brightness'}) · `
                : steps.source?.state === 'running'
                  ? 'looking at your photo… · '
                  : ''}
              {boxes > 0 ? `${boxes} label box${boxes === 1 ? '' : 'es'} kept still` : 'no labels: the detector finds the objects'}
            </p>
          </section>
        )}
        {depth && (
          <StepCard step={depth} number={number('depth')} className="area-depth" note={`Depth Anything · near is bright${seconds(depth.seconds)}`}>
            <Output step={depth} src={art.depth} alt="Depth map: near is bright, far is dark" />
          </StepCard>
        )}

        {scene && (
          <StepCard
            step={scene}
            number={number('scene')}
            className="area-scene"
            note={
              scene.state === 'done'
                ? art.segmentation
                  ? `scene: ${art.scene ?? 'unknown'}${seconds(scene.seconds)}`
                  : `no segmentation (${art.segmentation_error ?? 'not run'}): colour rules instead`
                : 'SegFormer · decides where rain and snow can land'
            }
          >
            <Output step={scene} src={art.segmentation} alt="What segmentation found: sky, road, cars and street lights" />
            {art.segmentation && (
              <ul className="segment-keys" aria-label="Colours">
                {SEGMENT_KEYS.map(([cls, text]) => (
                  <li key={cls} className={`seg-${cls}`}>
                    {text}
                  </li>
                ))}
              </ul>
            )}
          </StepCard>
        )}

        {controls && (
          <StepCard step={controls} number={number('controls')} className="area-controls" note={`keeps object outlines${seconds(controls.seconds)}`}>
            <Output step={controls} src={art.canny} alt="Canny edge map" />
          </StepCard>
        )}

        {promptStep && (
          <StepCard step={promptStep} number={number('prompt')} className="area-prompt" note={`built from your sliders${seconds(promptStep.seconds)}`}>
            {prompt ? (
              <>
                <ul className="chips" aria-label="Prompt phrases">
                  {prompt.text
                    .split(/,\s*/)
                    .filter(Boolean)
                    .map((p) => (
                      <li key={p}>{p}</li>
                    ))}
                  {prompt.dropped.map((p) => (
                    <li key={`x${p}`} className="dropped" title="cut to fit CLIP's 77 tokens">
                      {p}
                    </li>
                  ))}
                </ul>
                <p className="mono">
                  {prompt.strength !== null
                    ? `strength ${prompt.strength.toFixed(2)}${prompt.scales ? ` · ControlNet ${prompt.scales.map((s) => s.toFixed(2)).join(' / ')}` : ''}`
                    : 'preview: no diffusion strength'}
                </p>
              </>
            ) : promptStep.state === 'running' ? (
              <StepLoading step={promptStep} short />
            ) : (
              <div className="step-img empty-img short" />
            )}
          </StepCard>
        )}

        {diffusionStep &&
          (diffusionStep.state === 'skipped' ? (
            <StepCard
              step={diffusionStep}
              number={0}
              className="area-diffusion skipped-card"
              note="Real diffusion is off: this is the quick physics preview."
            />
          ) : (
            <StepCard step={diffusionStep} number={number('diffusion')} className="area-diffusion diffusion-card">
              <Output step={diffusionStep} src={art.preview} className="blurry" alt="Rough preview of the image being painted" />
              <p className="big">
                {diffusion ? diffusion.step : 0} <span>of {diffusion ? diffusion.steps : '…'} steps</span>
              </p>
              <div className="bar small" aria-hidden="true">
                <span style={{ width: `${diffusion ? (diffusion.step / Math.max(1, diffusion.steps)) * 100 : 0}%` }} />
              </div>
              <p className="step-note">
                ControlNet img2img{workSize && ` · ${workSize}`}
                {boxes > 0 ? ` · ${boxes} label box${boxes === 1 ? '' : 'es'} pinned` : ''}
              </p>
            </StepCard>
          ))}

        {physics && (
          <StepCard
            step={physics}
            number={number('physics')}
            label={physicsLabel(weather)}
            className="area-physics"
            note={`physics layer, cannot move objects${seconds(physics.seconds)}`}
          >
            <Output step={physics} src={art.physics} alt="The picture with the weather on" />
          </StepCard>
        )}

        {check && (
          <StepCard
            step={check}
            number={check.state === 'skipped' ? 0 : number('check')}
            className="area-check"
            note={check.state === 'skipped' ? 'not requested' : 'decides pass, review or reject'}
          >
            {check.state === 'running' ? (
              <StepLoading step={check} short />
            ) : check.state === 'skipped' ? null : (
              <p>
                {labels > 0
                  ? `YOLO finds the ${labels} labeled object${labels === 1 ? '' : 's'} again, CLIP checks the weather.`
                  : 'YOLO compares the objects with the original, CLIP checks the weather.'}
              </p>
            )}
          </StepCard>
        )}
      </div>
  )
}
