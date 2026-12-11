import { useEffect, useState } from 'react'
import type { Job, JobStep, JobStepId } from '../../api/client'
import { prefersMotion } from '../motion/prefersMotion'

// True once `present` turns true while the grid shows this job (a step that finishes, a picture
// that comes in while you watch); false when it was already there when the job was first shown,
// so opening a finished run or a batch item dialog does not replay every arrival. `key` is the
// job: in batch the same grid follows one image to the next.
export function useArrived(present: boolean, key: unknown): boolean {
  const [seen, setSeen] = useState({ key, initial: present })
  if (seen.key !== key) setSeen({ key, initial: present }) // a new job: what it starts with counts as there
  const initial = seen.key === key ? seen.initial : present
  return present && !initial
}

// The pictures and facts each step brings (hidden while the replay has not reached the step).
const ARTIFACTS: Partial<Record<JobStepId, (keyof Job['artifacts'])[]>> = {
  source: ['source'],
  depth: ['depth'],
  scene: ['scene', 'segmentation', 'segmentation_error'],
  controls: ['canny'],
  prompt: ['prompt'],
  physics: ['physics'],
  details: ['details', 'details_zoom'],
}

const PHASE_MS = 350
const NO_SLOW = {}

// Fast steps (depth, scene, edges, prompt) can all finish between two polls (700 ms) and would
// land, and animate, at once. The grid replays the steps the server has finished one at a time
// instead: each shows as running for one phase, then done for one phase, before the next starts
// (about 0.7 s a step), a little behind the server. Skipped steps take no time. A job first seen
// finished (a batch item dialog, a run opened afterwards) and reduced motion are not replayed.
// Only the grid replays: the result itself is never held back. `slow`: steps that take more
// time to see (ms per phase); pass a constant.
export function useStagedJob(job: Job, phaseMs = PHASE_MS, slow: Partial<Record<JobStepId, number>> = NO_SLOW): Job {
  const fresh = () => ({ key: job.id, phase: job.status === 'done' || !prefersMotion() ? Infinity : 0 })
  const [stage, setStage] = useState(fresh)
  if (stage.key !== job.id) setStage(fresh())
  const phase = stage.key === job.id ? stage.phase : fresh().phase

  // the finished steps in order, up to the first one still to come
  const finished: JobStep[] = []
  for (const s of job.steps) {
    if (s.state !== 'done' && s.state !== 'skipped') break
    finished.push(s)
  }
  const target = 2 * finished.filter((s) => s.state === 'done').length

  const turn = finished.filter((s) => s.state === 'done')[Math.floor(phase / 2)]?.id
  const wait = (turn && slow[turn]) ?? phaseMs
  useEffect(() => {
    if (phase >= target) return
    const t = setTimeout(() => setStage((s) => (s.key === job.id ? { ...s, phase: s.phase + 1 } : s)), wait)
    return () => clearTimeout(t)
  }, [phase, target, job.id, wait])

  if (phase >= target) return job

  const artifacts = { ...job.artifacts }
  let slot = 0 // done steps before this one
  let diffusion = job.diffusion
  const steps: JobStep[] = []
  for (const [i, s] of job.steps.entries()) {
    const replayed = i < finished.length
    let state: JobStep['state']
    if (!replayed) state = 'waiting' // the replay has not caught up with the server yet
    else if (s.state === 'skipped') state = phase >= 2 * slot ? 'skipped' : 'waiting'
    // running from the moment the step before is done (two phases), so it never drops back
    else state = phase >= 2 * slot + 2 ? 'done' : phase >= 2 * slot ? 'running' : 'waiting'
    if (replayed && s.state === 'done') slot++
    if (state === 'waiting' || (state === 'running' && s.id !== 'diffusion')) {
      for (const k of ARTIFACTS[s.id] ?? []) delete artifacts[k]
    }
    if (s.id === 'diffusion' && state === 'waiting') diffusion = null
    steps.push(state === s.state ? s : { ...s, state, seconds: state === 'done' ? s.seconds : null })
  }
  return { ...job, status: job.status === 'done' ? 'running' : job.status, steps, artifacts, diffusion }
}
