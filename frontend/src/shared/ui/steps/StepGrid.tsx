import { useEffect, useRef, type CSSProperties, type ReactNode } from 'react'
import { Trans, useTranslation } from 'react-i18next'
import type { Job, JobStep, JobStepId, Verification, Weather } from '../../api/client'
import i18n from '../../i18n/i18n'
import { describeSource, describeWeather } from '../../lib/presets'
import { DecisionBadge, Ring } from '../labels/LabelCheck'
import { WeatherSpinner } from '../spinner/Spinner'
import { stepSummary } from '../../api/run'
import { useCountUp } from '../motion/useCountUp'
import { prefersMotion } from '../motion/prefersMotion'
import { CloseupIn } from './CloseupIn'
import { physicsLabel, precipOf, type Precip } from './precip'
import { RunDetails, type RunRecord } from './RunDetails'
import { stepLabel } from './stepLabel'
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

// A step's state in words (steps.state.*) and what each step is doing while it runs, shown
// under the spinner in its card (steps.doing.*, by step id).

const SLOW = { details: 900 } // ms a phase: time for its close-up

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
  const { t } = useTranslation()
  return (
    <div className={`step-img step-loading${short ? ' short' : ''}`} role="status">
      <WeatherSpinner />
      <span>{t(`steps.doing.${step.id}`)}…</span>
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
  const { t } = useTranslation()
  const title = label ?? stepLabel(step)
  // H2: a step that finishes while you watch pops its dot green and draws its check mark
  const justDone = useArrived(step.state === 'done', jobKey)
  return (
    <section
      className={`step-card ${step.state} ${className}`}
      data-step={step.id}
      aria-label={t('steps.cardLabel', { title, state: t(`steps.state.${step.state}`) })}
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

// Where the weather goes, for the scene card's note: steps.scene.lands.{rain,snow,fog}.

const capitalise = (s: string) => s.charAt(0).toUpperCase() + s.slice(1)

// the segmentation colours, by class (their words: steps.scene.keys.*)
const SEGMENT_KEYS = ['sky', 'road', 'ground', 'vehicle', 'light'] as const

// The job's steps by id (only those the server sent; an older server may leave some out),
// and the ones that count towards "Step N of M".
function jobSteps(job: Job) {
  const steps: Partial<Record<JobStepId, JobStep>> = Object.fromEntries(job.steps.map((s) => [s.id, s]))
  return { steps, counted: job.steps.filter((s) => s.state !== 'skipped') }
}

// The prompt's phrases (H5: they pop in in the order the model reads them when the prompt comes
// in while you watch; phrases cut to fit 77 tokens get a strike drawn through).
export function PromptChips({ prompt, arrived }: { prompt: { text: string; dropped: string[] }; arrived: boolean }) {
  const { t } = useTranslation()
  const phrases = prompt.text.split(/,\s*/).filter(Boolean)
  return (
    <ul className={`chips${arrived ? ' arrive' : ''}`} aria-label={t('steps.prompt.phrases')}>
      {phrases.map((p, i) => (
        <li key={p} style={{ '--i': i } as CSSProperties}>
          {p}
        </li>
      ))}
      {prompt.dropped.map((p, i) => (
        <li key={`x${p}`} className="dropped" title={t('steps.prompt.cut')} style={{ '--i': phrases.length + i } as CSSProperties}>
          {p}
        </li>
      ))}
    </ul>
  )
}

// P1: the prompt's numbers in words: how much the model may change (img2img strength) and how
// hard it holds on to the photo (the Canny, Depth and Tile ControlNet scales), as 0-100 meters.
// The exact numbers are in Run details' .json.
const HOLDS = ['keepShapes', 'keepLayout', 'keepColours'] as const

function PromptMeters({ strength, scales }: { strength: number; scales: number[] | null }) {
  const { t } = useTranslation()
  const rows: [string, number, boolean][] = [
    [t('steps.prompt.change'), strength, false],
    ...(scales ?? []).slice(0, 3).map((s, i) => [t(`steps.prompt.${HOLDS[i]}`), s, true] as [string, number, boolean]),
  ]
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
  const { t } = useTranslation()
  const target = v.target_text?.replace(/^a (photo of )?(a )?street (in |at |on |with )?/i, '') ?? null
  return (
    <div className="check-verdict">
      <Ring kept={v.kept} total={v.gt_boxes} decision={v.decision} small />
      <div>
        <DecisionBadge decision={v.decision} />
        <p>{v.gt_boxes > 0 ? t('steps.check.foundAgain', { kept: v.kept, count: v.gt_boxes }) : t('steps.check.nothingToCompare')}</p>
        {v.weather_ok !== null && (
          <p>
            {t('steps.check.weather')} <span className={v.weather_ok ? 'ok' : 'off'}>{v.weather_ok ? '✓' : '✗'}</span>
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
  const { t } = useTranslation()
  const shown = useCountUp(step, 600, 'last')
  return (
    <>
      <p className="big">
        {shown} <span>{t('steps.diffusion.ofSteps', { steps: steps || '…' })}</span>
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
  const { t } = useTranslation()
  const arrived = useArrived(!!src, jobKey)
  return (
    <div className="lands">
      <Output step={step} src={src} jobKey={jobKey} arrival="develop" alt={t('steps.physics.alt')} />
      {arrived && precip && <span className={`weather-burst burst-${precip}`} aria-hidden="true" />}
    </div>
  )
}

// The details card's picture: a close-up of the spot the step changed most, since the whole
// picture looks like the weather card's. When it comes in while you watch, the picture zooms into
// that spot as it was, then a line wipes it sharp. No close-up (nothing to see, an older
// server): the whole picture.
function DetailsOutput({ step, art, jobKey }: { step: JobStep; art: Job['artifacts']; jobKey: string }) {
  const { t } = useTranslation()
  const zoom = art.details_zoom
  const arrived = useArrived(!!zoom, jobKey)
  if (!zoom)
    return <Output step={step} src={art.details} jobKey={jobKey} arrival="develop" alt={t('steps.details.alt')} />
  return (
    <div className="closeup">
      <img className="step-img" src={jpeg(zoom.after)} alt={t('steps.details.closeupAlt')} />
      {arrived && <CloseupIn zoom={zoom} from={art.physics ?? art.details} />}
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
  const { t } = useTranslation()
  const { steps, counted } = jobSteps(job)
  const { depth, scene, controls, prompt: promptStep, diffusion: diffusionStep, physics, details, check } = steps
  const diffusion = job.diffusion
  const art = job.artifacts
  const prompt = art.prompt
  const look = art.source
  const verification = job.result?.verification ?? null
  const holds = boxes > 0 ? t('steps.diffusion.holds', { count: boxes }) : t('steps.diffusion.noHolds')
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
          <section className="step-card done area-input" data-step="input" aria-label={t('steps.input.title')}>
            <p className="step-title">{t('steps.input.title')}</p>
            <img className="step-img" src={source} alt={t('steps.input.alt')} />
            <ul className="step-tags" aria-label={t('steps.input.about')}>
              {look ? (
                <li title={look.method === 'clip' ? t('steps.input.byClip') : t('steps.input.byBrightness')}>
                  {describeSource(look).replace(', ', ' · ')}
                </li>
              ) : (
                steps.source?.state === 'running' && <li>{t('steps.input.looking')}</li>
              )}
              <li>{boxes > 0 ? t('steps.input.labels', { count: boxes }) : t('steps.input.noLabels')}</li>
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
            note={`${precip === 'fog' ? t('steps.depth.noteFog') : t('steps.depth.noteKeep')}${seconds(depth.seconds)}`}
          >
            <Output step={depth} src={art.depth} jobKey={key} arrival="scan" alt={t('steps.depth.alt')} />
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
                t('steps.scene.noModel')
              ) : scene.state === 'done' ? (
                <>
                  <b>{capitalise(art.scene ?? t('steps.scene.street'))}</b> ·{' '}
                  {precip ? t(`steps.scene.lands.${precip}`) : t('steps.scene.found')}
                  {seconds(scene.seconds)}
                </>
              ) : (
                t('steps.scene.finds')
              )
            }
          >
            <Output step={scene} src={art.segmentation} jobKey={key} arrival="spread" alt={t('steps.scene.alt')} />
            {/* the legend keeps its room before the colours are in, so the card does not grow */}
            <ul
              className={`segment-keys${art.segmentation ? '' : ' reserve'}`}
              aria-label={art.segmentation ? t('steps.scene.colours') : undefined}
              aria-hidden={art.segmentation ? undefined : true}
            >
              {SEGMENT_KEYS.map((cls) => (
                <li key={cls} className={`seg-${cls}`}>
                  {t(`steps.scene.keys.${cls}`)}
                </li>
              ))}
            </ul>
          </StepCard>
        )}

        {controls && (
          <StepCard step={controls} number={number('controls')} jobKey={key} tech="Canny" className="area-controls" note={`${t('steps.controls.note')}${seconds(controls.seconds)}`}>
            <Output step={controls} src={art.canny} jobKey={key} arrival="trace" alt={t('steps.controls.alt')} />
          </StepCard>
        )}

        {promptStep && (
          <StepCard
            step={promptStep}
            number={number('prompt')}
            jobKey={key}
            tech={t('steps.tech.clipText')}
            className="area-prompt"
            note={
              <>
                {weather ? (
                  <Trans i18nKey="steps.prompt.from" values={{ weather: describeWeather(weather).label }} components={{ b: <b /> }} />
                ) : (
                  t('steps.prompt.fromYours')
                )}
                {prompt && prompt.dropped.length > 0 && ` ${t('steps.prompt.struck')}`}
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
                    <p className="prompt-preview">{t('steps.prompt.preview')}</p>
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
              note={t('steps.diffusion.skipped')}
            />
          ) : (
            <StepCard step={diffusionStep} number={number('diffusion')} jobKey={key} tech="ControlNet" className="area-diffusion diffusion-card">
              <Output
                step={diffusionStep}
                src={art.preview}
                jobKey={key}
                className="blurry"
                alt={t('steps.diffusion.alt')}
                style={{ '--f': diffusion ? diffusion.step / Math.max(1, diffusion.steps) : 0 } as CSSProperties}
              />
              {diffusionStep.state === 'done' ? (
                // D1: nothing left to count once done: one line with the steps, size and time
                <div className="diffusion-done">
                  <p>
                    <b>{diffusion ? t('steps.diffusion.steps', { count: diffusion.step }) : t('steps.diffusion.done')}</b>
                    {workSize && ` ${t('steps.diffusion.at', { size: workSize })}`}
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
            label={physicsLabel(precip)}
            tech={t('steps.tech.physics')}
            className="area-physics"
            note={`${t('steps.physics.note')}${seconds(physics.seconds)}`}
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
            note={`${art.details_zoom ? t('steps.details.noteZoom') : t('steps.details.note')}${seconds(details.seconds)}`}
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
            note={check.state === 'skipped' ? t('steps.check.notRequested') : undefined}
          >
            {check.state === 'skipped' ? null : (
              // as tall as the spinner, so the card keeps its size while the check runs
              <div className="check-body">
                {check.state === 'running' ? (
                  <StepLoading step={check} short />
                ) : check.state === 'done' && verification ? (
                  <CheckVerdict v={verification} />
                ) : check.state === 'done' ? (
                  <p>{job.result?.verification_error ? t('steps.check.failed') : t('steps.check.notChecked')}</p>
                ) : (
                  <p>{labels > 0 ? t('steps.check.findsLabeled', { count: labels }) : t('steps.check.findsObjects')}</p>
                )}
              </div>
            )}
          </StepCard>
        )}

        {showRecord && <RunDetails record={record} reveal={follow && recordArrived} onShown={onShown} />}
        {/* its place beside the check while the run goes on, so the check keeps its width */}
        {(job.status === 'queued' || job.status === 'running') && check && (
          <div className="step-card waiting run-details" aria-hidden="true">
            <p className="step-title">{t('steps.runDetails.title')}</p>
          </div>
        )}
      </div>
  )
}

// T1: the run's time in one place, and where most of it went when one step took most of it
// ("12 s · most of it diffusion (9 s)").
function timeSpent(job: Job): string {
  const total = Math.max(1, Math.round(job.elapsed_s))
  const slowest = job.steps.reduce<JobStep | null>((a, s) => ((s.seconds ?? 0) > (a?.seconds ?? 0) ? s : a), null)
  if (!slowest?.seconds || slowest.seconds < Math.max(2, job.elapsed_s / 2)) return i18n.t('steps.summary.onServer', { total })
  return i18n.t('steps.summary.mostly', { total, label: stepLabel(slowest).toLowerCase(), seconds: Math.round(slowest.seconds) })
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
  const { t } = useTranslation()
  const job = useStagedJob(serverJob, undefined, SLOW)
  const running = job.status === 'queued' || job.status === 'running'
  if (!running && job.steps.length === 0) return null // an old job that reported no steps
  return (
    <details className={`how-made smooth ${className}`}>
      <summary>
        {t('steps.summary.title')}{' '}
        <span>
          · {running ? (stepSummary(job) ?? t('steps.summary.starting')) : timeSpent(job)}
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
