import { useId } from 'react'
import { useTranslation } from 'react-i18next'
import type { Job } from '../../api/client'
import { WeatherSpinner } from '../spinner/Spinner'
import { HoverTip, InfoIcon } from '../tip/HoverTip'
import { stepLabel } from './stepLabel'
import './RunProgress.css'

const jpeg = (b64: string) => `data:image/jpeg;base64,${b64}`

// The run's progress, drawn inside an After frame (single's Before & after card, batch's
// "Now making" card): a strip at the bottom with heading, time left and a striped bar that moves
// while it works. Before the server reports steps (starting, waiting in line, or an older server
// without the job API: `legacy`) the weather spinner turns in the middle of the frame and the
// strip's ⓘ says why it waits (layout A of the progress board, user's choice).
export function RunProgress({
  job,
  estimate = null,
  legacy = false,
}: {
  job: Job
  estimate?: number | null // seconds, before the server gives its own
  legacy?: boolean
}) {
  const counted = job.steps.filter((s) => s.state !== 'skipped')
  const done = counted.filter((s) => s.state === 'done').length
  const running = counted.find((s) => s.state === 'running')
  const diffusion = job.diffusion
  // diffusion counts as a part step while it runs
  const partial = running?.id === 'diffusion' && diffusion ? diffusion.step / Math.max(1, diffusion.steps) : 0
  const percent = Math.round(((done + partial) / Math.max(1, counted.length)) * 100)
  const eta = job.eta_s ?? (job.elapsed_s === 0 ? estimate : null)
  const queued = job.status === 'queued' && job.queue_position !== null
  const tipId = useId()
  const { t } = useTranslation()

  let heading = t('steps.progress.finishing')
  let waiting: string | null = null
  if (legacy) {
    heading = t('steps.progress.working')
    waiting = t('steps.progress.legacy')
  } else if (queued) {
    heading = t('steps.progress.queued', { position: job.queue_position })
    waiting = t('steps.progress.ahead', { count: job.queue_position ?? 0 })
  } else if (job.status === 'queued') {
    heading = t('steps.progress.starting')
    waiting = t('steps.progress.wakingUp')
  } else if (running) {
    heading = t('steps.progress.step', { step: done + 1, total: counted.length, label: stepLabel(running).toLowerCase() })
  }

  return (
    <>
      {waiting && (
        <div className="run-spinner">
          <WeatherSpinner />
        </div>
      )}
      <section className="run-progress" aria-label={t('steps.progress.label')}>
        <div className="progress-head">
          <h3>
            {heading}
            {waiting && (
              <HoverTip id={tipId} className="run-why" label={<InfoIcon label={t('steps.progress.why')} />}>
                {waiting}
              </HoverTip>
            )}
          </h3>
          <p>
            {eta !== null && <b>{t('steps.progress.left', { seconds: Math.max(1, Math.round(eta)) })}</b>}
            {eta !== null && job.elapsed_s > 0 && ' · '}
            {job.elapsed_s > 0 && t('steps.progress.soFar', { seconds: Math.round(job.elapsed_s) })}
          </p>
        </div>
        <div
          className="bar live"
          role="progressbar"
          aria-label={t('steps.progress.bar')}
          aria-valuemin={0}
          aria-valuemax={100}
          aria-valuenow={percent}
        >
          <span style={{ width: `${percent}%` }} />
        </div>
        {/* the ⓘ shows it on demand; screen readers hear it when it changes */}
        {waiting && (
          <span className="visually-hidden" role="status">
            {waiting}
          </span>
        )}
      </section>
    </>
  )
}

// The After frame while a run goes: the photo faded (or the live diffusion preview once there
// is one) behind the progress. The caller sizes the frame (className).
export function RunningFrame({
  job,
  source,
  estimate = null,
  legacy = false,
  className = '',
}: {
  job: Job | null
  source: string | null // the photo being worked on
  estimate?: number | null
  legacy?: boolean
  className?: string
}) {
  return (
    <div className={`after-running ${className}`}>
      {job?.artifacts.preview ? (
        <img className="after-backdrop live" src={jpeg(job.artifacts.preview)} alt="" />
      ) : (
        source && <img className="after-backdrop" src={source} alt="" />
      )}
      {job && <RunProgress job={job} estimate={estimate} legacy={legacy} />}
    </div>
  )
}
