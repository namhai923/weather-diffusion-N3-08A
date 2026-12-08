// The run card of single and batch: the real-diffusion switch and the time estimate. The view adds
// its own hints, button and error below (children).
import type { ReactNode } from 'react'
import type { Estimate } from '../../lib/runTiming'
import { formatDuration } from '../../lib/runTiming'

export function RunCard({
  label,
  useDiffusion,
  onUseDiffusion,
  estimate,
  photos = 1,
  children,
}: {
  label: string
  useDiffusion: boolean
  onUseDiffusion: (on: boolean) => void
  estimate: Estimate // per image
  photos?: number // how many images the run makes; 0 shows the time per photo
  children?: ReactNode
}) {
  const perImage = estimate.seconds
  return (
    <section className="card run-card pinned" aria-label={label}>
      <label className="switch">
        <input type="checkbox" checked={useDiffusion} onChange={(e) => onUseDiffusion(e.target.checked)} />
        <span className="switch-track" aria-hidden="true" />
        <span>
          <b>Real diffusion</b>
          <small>Needs the GPU server. Off = quick physics preview.</small>
        </span>
      </label>
      <p className="estimate" title={estimate.note}>
        Estimated time <b>≈ {formatDuration(Math.max(1, photos) * perImage)}</b>
        {photos === 0 && ' per photo'}
        <small>
          {photos > 1 ? `${photos} photos × ≈ ${Math.round(perImage)} s, ` : ''}
          {estimate.note}
        </small>
      </p>
      {children}
    </section>
  )
}
