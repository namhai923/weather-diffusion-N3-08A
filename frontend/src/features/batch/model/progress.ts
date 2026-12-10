// What the batch page says about its images: which the filter shows, how
// far the running one is, the pace.
import type { Job, Verification } from '../../../shared/api/client'
import { isFinished, type BatchItem } from './batch'

export type Filter = 'all' | Verification['decision'] | 'failed'

export const matches = (i: BatchItem, f: Filter) =>
  f === 'all' || (f === 'failed' ? i.status === 'failed' : i.status === 'done' && i.result?.verification?.decision === f)

// An image back from the server, or on it and reporting its steps, opens its dialog.
export const isOpenable = (i: BatchItem) => i.status === 'done' || (i.job !== null && !isFinished(i))

// 0..1: the steps of a running job that are behind it, with the diffusion steps in between.
export function jobShare(job: Job | null): number {
  const steps = job?.steps.filter((s) => s.state !== 'skipped') ?? []
  if (steps.length === 0) return 0
  const done = steps.filter((s) => s.state === 'done').length
  const diffusing = steps.some((s) => s.id === 'diffusion' && s.state === 'running')
  const inside = diffusing && job?.diffusion ? job.diffusion.step / job.diffusion.steps : 0
  return Math.min(1, (done + inside) / steps.length)
}

// Images per hour, rounded to what the estimate is worth: 4098 -> "4,100".
export function perHour(secondsPerImage: number): string {
  const n = 3600 / secondsPerImage
  const step = n >= 1000 ? 100 : n >= 100 ? 10 : 1
  return (Math.round(n / step) * step).toLocaleString('en-US')
}
