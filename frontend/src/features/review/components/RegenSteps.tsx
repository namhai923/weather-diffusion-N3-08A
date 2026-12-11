import { useEffect, useEffectEvent } from 'react'
import type { Job, JobStep } from '../../../shared/api/client'
import { CheckedImage, DecisionBadge } from '../../../shared/ui/labels/LabelCheck'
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

const SLOW = { prompt: 900 } // time to read the words

// A regenerate, over the review's picture: what the newest step made, large (a picture, the
// prompt's words, then the check going over the new image and its boxes landing), all steps as a strip
// under it. A quick run ends between two polls, so its steps are replayed one at a time;
// `onShown` says when the last one has been seen. Until the server reports steps (and on a
// phone, where the strip would be stamps) it is the running frame of single and batch.
export function RegenSteps({
  job,
  legacy,
  source,
  onShown,
}: {
  job: Job | null
  legacy: boolean
  source: string | null
  onShown: () => void
}) {
  if (!job || legacy) return <RunningFrame job={job} legacy={legacy} source={source} />
  return <Steps live={job} source={source} onShown={onShown} />
}

function Steps({ live, source, onShown }: { live: Job; source: string | null; onShown: () => void }) {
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
  const prompt = live.artifacts.prompt // shown through its whole turn, not only once it is done
  const newest = steps
    .filter((s) => pictureOf(s, job) || (s.id === 'prompt' && s.state !== 'waiting' && prompt))
    .at(-1)
  const picture = newest && pictureOf(newest, job)
  return (
    <div className="regen-steps">
      <RunningFrame job={job} source={source} className="regen-phone" />
      <div className="regen-now">
        {checked && live.result ? (
          <>
            <CheckedImage src={jpeg(live.result.image)} verification={checked} alt="" />
            <span className="regen-verdict">
              <DecisionBadge decision={checked.decision} />
            </span>
          </>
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
        {now?.id === 'check' && <span className="regen-scan" aria-hidden="true" />}
        <p role="status">
          {now ? `Step ${at + 1} of ${steps.length} · ${now.label}` : ended ? 'Done' : 'Starting'}
          {now?.id === 'diffusion' && job.diffusion && (
            <small>
              {job.diffusion.step} of {job.diffusion.steps}
            </small>
          )}
        </p>
      </div>
      <ol className="regen-strip" aria-label="Steps">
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
              {s.label}
            </li>
          )
        })}
      </ol>
    </div>
  )
}
