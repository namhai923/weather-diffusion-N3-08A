// One generation run: start the job, poll it, fall back to POST /api/generate on an older
// server, time it, and turn its failure into text. Single, Batch and Regenerate (review queue)
// all run through here; the views only render the progress and the outcome.

import {
  ApiError,
  API_URL,
  generate,
  getJob,
  pendingJob,
  startJob,
  type GenerateResult,
  type Job,
  type LabeledBox,
  type Weather,
} from './client'
import i18n from '../i18n/i18n'

export type RunInput = {
  file: File
  weather: Weather
  useDiffusion: boolean
  labels: LabeledBox[] // pinned during diffusion; those with a category are checked
}

// What the run shows while it goes. `legacy`: the server has no job API, so `job` stays the
// pending one (no steps) until the result comes.
export type RunProgress = { job: Job; legacy: boolean }

export type FinishedRun = RunInput & {
  result: GenerateResult
  seconds: number // the server's working time (wall clock on an older server): feeds the estimate
}

export const POLL_MS = import.meta.env.MODE === 'test' ? 5 : 700

const sleep = (ms: number) => new Promise((resolve) => setTimeout(resolve, ms))

// Run one generation, passing every state to onProgress (first the pending job, at once).
export async function runGeneration(
  input: RunInput,
  onProgress: (p: RunProgress) => void,
  baseUrl: string = API_URL,
): Promise<FinishedRun> {
  const mode = input.useDiffusion ? 'diffusion' : 'preview'
  const options = { useDiffusion: input.useDiffusion, boxes: input.labels, baseUrl }
  const started = performance.now()
  onProgress({ job: pendingJob(mode), legacy: false })
  let job: Job
  try {
    job = await startJob(input.file, input.weather, options)
  } catch (e) {
    if (!(e instanceof ApiError && e.status === 404)) throw e
    onProgress({ job: pendingJob(mode), legacy: true })
    const result = await generate(input.file, input.weather, options)
    return { ...input, result, seconds: (performance.now() - started) / 1000 }
  }
  onProgress({ job, legacy: false })
  while (job.status === 'queued' || job.status === 'running') {
    await sleep(POLL_MS)
    try {
      job = await getJob(job.id, baseUrl)
    } catch (e) {
      // jobs live in server memory: a restart or the 1 h limit forgets them
      if (e instanceof ApiError && e.status === 404) throw new Error(i18n.t('run.error.lost'))
      throw e
    }
    onProgress({ job, legacy: false })
  }
  if (job.status === 'failed' || !job.result) throw new Error(job.error ?? i18n.t('run.error.failed'))
  return { ...input, result: job.result, seconds: job.elapsed_s }
}

// The text a view shows for a failed run.
export const failureText = (e: unknown): string => (e instanceof Error ? e.message : String(e))

// "Step 2 of 6" while the job runs on the server; null before that (starting, in line, older server).
export function stepSummary(job: Job | null): string | null {
  if (!job || job.status !== 'running') return null
  const counted = job.steps.filter((s) => s.state !== 'skipped')
  if (counted.length === 0) return null
  const done = counted.filter((s) => s.state === 'done').length
  return i18n.t('run.stepOf', { step: Math.min(done + 1, counted.length), total: counted.length })
}
