import { act, renderHook } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { pendingJob, type Job, type JobStep, type JobStepId } from '../../api/client'
import { setReducedMotion } from '../motion/testMotion'
import { useStagedJob } from './stepMotion'

const step = (id: JobStepId, state: JobStep['state']): JobStep => ({ id, label: id, state, seconds: 0.2 })
const job = (steps: JobStep[], fields: Partial<Job> = {}): Job => ({ ...pendingJob('preview'), id: 'j1', status: 'running', steps, ...fields })
// one replay phase per act: the next timer is set after React renders
const tick = (n: number) => {
  for (let i = 0; i < n; i++) act(() => vi.advanceTimersByTime(100))
}
const states = (j: Job) => j.steps.map((s) => s.state).join(' ')

beforeEach(() => vi.useFakeTimers())
afterEach(() => {
  vi.useRealTimers()
  setReducedMotion(null)
})

describe('useStagedJob', () => {
  it('replays steps that finished between two polls one at a time', () => {
    setReducedMotion(false)
    const first = job([step('depth', 'running'), step('scene', 'waiting'), step('controls', 'waiting')])
    const { result, rerender } = renderHook(({ j }) => useStagedJob(j, 100), { initialProps: { j: first } })
    expect(states(result.current)).toBe('running waiting waiting')

    // the next poll: depth and scene both done, with their pictures
    const next = job([step('depth', 'done'), step('scene', 'done'), step('controls', 'running')], {
      artifacts: { depth: 'ZA==', segmentation: 'cw==' },
    })
    rerender({ j: next })
    expect(states(result.current)).toBe('running waiting waiting')
    expect(result.current.artifacts.depth).toBeUndefined()

    act(() => vi.advanceTimersByTime(100))
    expect(states(result.current)).toBe('running waiting waiting') // two phases running
    act(() => vi.advanceTimersByTime(100))
    expect(states(result.current)).toBe('done running waiting')
    expect(result.current.artifacts.depth).toBe('ZA==')
    expect(result.current.artifacts.segmentation).toBeUndefined()

    tick(2)
    // caught up: the server's own job again
    expect(result.current).toBe(next)
  })

  it('keeps a step running when the server finishes it after the replay caught up', () => {
    setReducedMotion(false)
    const a = job([step('depth', 'done'), step('scene', 'running')])
    const { result, rerender } = renderHook(({ j }) => useStagedJob(j, 100), { initialProps: { j: job([step('depth', 'running'), step('scene', 'waiting')]) } })
    rerender({ j: a })
    tick(2)
    expect(result.current).toBe(a)
    rerender({ j: job([step('depth', 'done'), step('scene', 'done')]) })
    expect(states(result.current)).toBe('done running')
  })

  it('holds a finished job as running until the replay ends', () => {
    setReducedMotion(false)
    const { result, rerender } = renderHook(({ j }) => useStagedJob(j, 100), { initialProps: { j: job([step('depth', 'running')]) } })
    const done = job([step('depth', 'done'), step('check', 'skipped')], { status: 'done' })
    rerender({ j: done })
    expect(result.current.status).toBe('running')
    tick(2)
    expect(result.current).toBe(done)
  })

  it('does not replay a job first seen finished, or without motion', () => {
    setReducedMotion(false)
    const done = job([step('depth', 'done'), step('scene', 'done')], { status: 'done' })
    expect(renderHook(() => useStagedJob(done)).result.current).toBe(done)

    setReducedMotion(true)
    const running = job([step('depth', 'done'), step('scene', 'running')])
    expect(renderHook(() => useStagedJob(running)).result.current).toBe(running)
  })
})
