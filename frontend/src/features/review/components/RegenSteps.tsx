import { useEffect, useEffectEvent } from 'react'
import { useTranslation } from 'react-i18next'
import type { Job, JobStep, Weather } from '../../../shared/api/client'
import { CheckedImage, DecisionBadge } from '../../../shared/ui/labels/LabelCheck'
import { stepLabel } from '../../../shared/ui/steps/stepLabel'
import { CloseupIn } from '../../../shared/ui/steps/CloseupIn'
import { physicsLabel, precipOf } from '../../../shared/ui/steps/precip'
import { RunningFrame } from '../../../shared/ui/steps/RunProgress'
import { PromptChips } from '../../../shared/ui/steps/StepGrid'
import { useStagedJob } from '../../../shared/ui/steps/stepMotion'

const jpeg = (b64: string) => `data:image/jpeg;base64,${b64}`

// The picture a step has made so far
function pictureOf(step: JobStep, job: Job): string | undefined {
  if (step.state === 'waiting') return undefined
  const a = job.artifacts
  const made: Partial<Record<JobStep['id'], string>> = {
    depth: a.depth,
    scene: a.segmentation,
    controls: a.canny,
    diffusion: a.preview,
    physics: a.physics,
    details: a.details,
  }
  return made[step.id]
}

const SLOW = { prompt: 900, physics: 750, details: 1550, check: 740 } // ms a phase: time to read the words, for the weather to pass, for the close-up, to see the boxes being looked for

// A regenerate, over the review's picture: what the newest step made, large (a picture, the
// prompt's words, then the check's boxes looked for on the new image and coloured), all steps as a strip
// under it. A quick run ends between two polls, so its steps are replayed one at a time;
// `onShown` says when the last one has been seen. Until the server reports steps (and on a
// phone, where the strip would be stamps) it is the running frame of single and batch.
export function RegenSteps({
  job,
  legacy,
  weather,
  source,
  onShown,
}: {
  job: Job | null
  legacy: boolean
  weather: Weather
  source: string | null
  onShown: () => void
}) {
  if (!job || legacy) return <RunningFrame job={job} legacy={legacy} source={source} />
  return <Steps live={job} weather={weather} source={source} onShown={onShown} />
}

function Steps({ live, weather, source, onShown }: { live: Job; weather: Weather; source: string | null; onShown: () => void }) {
  const { t } = useTranslation()
  const job = useStagedJob(live, undefined, SLOW)
  const ended = job.status === 'done'
  const checked = ended ? live.result?.verification : null
  const shown = useEffectEvent(onShown)
  useEffect(() => {
    if (!ended) return
    const t = setTimeout(() => shown(), checked ? 1900 : 700) // time to see the boxes land
    return () => clearTimeout(t)
  }, [ended, checked])

  const steps = job.steps.filter((s) => s.id !== 'source' && s.state !== 'skipped')
  if (!job.steps.some((s) => s.state === 'done' || s.state === 'running')) return <RunningFrame job={job} source={source} />

  const at = steps.findIndex((s) => s.state === 'running')
  const now = at >= 0 ? steps[at] : undefined
  // what a step made is shown through its whole turn, under its own name, not only once it is
  // done (the replay is behind the server, which has it already)
  const prompt = live.artifacts.prompt
  // the check: its boxes wait, white and dashed, until the call colours them
  const looking = now?.id === 'check' && !!live.result?.verification
  const newest = steps
    .filter((s) => pictureOf(s, live) || (s.id === 'prompt' && s.state !== 'waiting' && prompt))
    .at(-1)
  const picture = newest && pictureOf(newest, live)
  const zoom = live.artifacts.details_zoom
  const precip = precipOf(weather)
  const label = (s: JobStep) => (s.id === 'physics' ? physicsLabel(precip) : stepLabel(s))
  return (
    <div className="regen-steps">
      <RunningFrame job={job} source={source} className="regen-phone" />
      <div className={`regen-now${looking ? ' looking' : ''}`}>
        {live.result && (checked || looking) ? (
          <>
            <CheckedImage src={jpeg(live.result.image)} verification={live.result.verification} alt="" />
            {checked && (
              <span className="regen-verdict">
                <DecisionBadge decision={checked.decision} />
              </span>
            )}
          </>
        ) : newest && picture && (newest.id === 'physics' || newest.id === 'details') ? (
          <div key={newest.id} className="regen-frame">
            <img src={jpeg(picture)} alt="" />
            {newest.id === 'physics' && precip && <span className={`weather-burst burst-${precip}`} aria-hidden="true" />}
            {newest.id === 'details' && zoom && <CloseupIn zoom={zoom} from={live.artifacts.physics} to={picture} />}
          </div>
        ) : newest && picture ? (
          <img key={newest.id} src={jpeg(picture)} alt="" />
        ) : newest && prompt ? (
          <div key="prompt" className="regen-words">
            {source && <img className="faded" src={source} alt="" />}
            <PromptChips prompt={prompt} arrived />
          </div>
        ) : (
          source && <img className="faded" src={source} alt="" />
        )}
        <p role="status">
          {now
            ? t('review.steps.step', { n: at + 1, total: steps.length, label: label(now) })
            : ended
              ? t('review.steps.done')
              : t('review.steps.starting')}
          {now?.id === 'diffusion' && job.diffusion && (
            <small>
              {t('review.steps.diffusion', { n: job.diffusion.step, total: job.diffusion.steps })}
            </small>
          )}
        </p>
      </div>
      <ol className="regen-strip" aria-label={t('review.steps.strip')}>
        {steps.map((s) => {
          const done = s.state === 'done'
          const small = s.state === 'done' ? pictureOf(s, job) : undefined
          return (
            <li key={s.id} className={s.state}>
              <span>{small ? <img src={jpeg(small)} alt="" /> : done && s.id === 'check' && checked ? (
                  <DecisionBadge decision={checked.decision} />
                ) : done && s.id === 'prompt' ? (
                  <i className="regen-lines" />
                ) : done ? (
                  '✓'
                ) : (
                  s.state === 'running' && <i className="regen-spin" />
                )}</span>
              {label(s)}
            </li>
          )
        })}
      </ol>
    </div>
  )
}
