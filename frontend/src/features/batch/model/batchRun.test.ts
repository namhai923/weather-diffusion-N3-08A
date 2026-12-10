import { describe, expect, it, vi } from 'vitest'
import { pendingJob, type GenerateResult } from '../../../shared/api/client'
import type { FinishedRun, RunInput, RunProgress } from '../../../shared/api/run'
import { WEATHERS, look } from '../../../shared/lib/presets'
import { createRunTiming } from '../../../shared/lib/runTiming'
import { createBatchRun } from './batchRun'

const rain = look(WEATHERS.find((p) => p.id === 'rain')!, 'day')
const RESULT: GenerateResult = { image: 'AAAA', meta: {} }
const photo = (name: string) => new File(['x'], name, { type: 'image/jpeg' })

// A fake Generation run: each call waits until the test settles it.
function fakeRuns() {
  const calls: { input: RunInput; progress: (p: RunProgress) => void; done: (seconds?: number) => void; fail: (e: Error) => void }[] = []
  const run = vi.fn(
    (input: RunInput, progress: (p: RunProgress) => void) =>
      new Promise<FinishedRun>((resolve, reject) => {
        calls.push({
          input,
          progress,
          done: (seconds = 2) => resolve({ ...input, result: RESULT, seconds }),
          fail: reject,
        })
      }),
  )
  return { run, calls }
}

const tick = () => new Promise((r) => setTimeout(r, 0))

function setup(names = ['a.jpg', 'b.jpg', 'c.jpg'], { useDiffusion = false } = {}) {
  const { run, calls } = fakeRuns()
  const onFinished = vi.fn()
  let clock = 1000
  const timing = createRunTiming()
  const batch = createBatchRun({ run, onFinished, timing, now: () => clock })
  const labels: Record<string, { box: [number, number, number, number]; category: string }[]> = {
    'a.jpg': [{ box: [1, 2, 3, 4], category: 'car' }],
  }
  batch.start({ photos: names.map(photo), look: rain, labelsFor: (n) => labels[n], useDiffusion })
  return { batch, calls, onFinished, timing, advance: (ms: number) => (clock += ms) }
}

const statuses = (b: ReturnType<typeof createBatchRun>) => b.getSnapshot().items.map((i) => i.status)

describe('batch run', () => {
  it('plans one item per photo in the batch weather, with the photo labels', () => {
    const { batch, calls } = setup()
    const items = batch.getSnapshot().items
    expect(items.map((i) => i.key)).toEqual(['0:rain', '1:rain', '2:rain'])
    expect(items[0]).toMatchObject({ hasLabels: true, boxes: [{ box: [1, 2, 3, 4], category: 'car' }] })
    expect(items[1]).toMatchObject({ hasLabels: false, boxes: [] })
    expect(calls[0].input).toMatchObject({ weather: rain.weather, useDiffusion: false, labels: items[0].boxes })
  })

  it('runs two at a time and starts the next when one comes back', async () => {
    const { batch, calls } = setup()
    expect(calls).toHaveLength(2)
    expect(statuses(batch)).toEqual(['queued', 'queued', 'waiting'])
    calls[0].done()
    await tick()
    expect(calls).toHaveLength(3)
    expect(statuses(batch)).toEqual(['done', 'queued', 'queued'])
  })

  it('shows the job progress on its item', () => {
    const { batch, calls } = setup()
    calls[0].progress({ job: { ...pendingJob('preview'), id: 'j1', status: 'running', elapsed_s: 3 }, legacy: false })
    expect(batch.getSnapshot().items[0]).toMatchObject({ status: 'running', seconds: 3 })
    calls[1].progress({ job: pendingJob('preview'), legacy: true })
    expect(batch.getSnapshot().items[1]).toMatchObject({ status: 'running', job: null })
  })

  it('adds photos to a running batch and takes waiting ones out', async () => {
    const { batch, calls } = setup()
    batch.add([photo('d.jpg')], () => undefined)
    expect(batch.getSnapshot().items.map((i) => i.key)).toEqual(['0:rain', '1:rain', '2:rain', '3:rain'])
    batch.remove('0:rain') // on the server: stays
    batch.remove('2:rain')
    expect(statuses(batch)).toEqual(['queued', 'queued', 'waiting'])
    calls[0].done()
    await tick()
    expect(calls[2].input.file.name).toBe('d.jpg')
    expect(batch.getSnapshot().items[0].endedAt).toBe(1000)
  })

  it('keeps the finished job on its item for how it was made', async () => {
    const { batch, calls } = setup()
    const job = { ...pendingJob('preview'), id: 'j1', status: 'done' as const, elapsed_s: 2 }
    calls[0].progress({ job, legacy: false })
    calls[0].done()
    await tick()
    expect(batch.getSnapshot().items[0]).toMatchObject({ status: 'done', job })
  })

  it('hands each finished image over and keeps failures as text', async () => {
    const { batch, calls, onFinished } = setup(['a.jpg', 'b.jpg'])
    calls[0].done()
    calls[1].fail(new Error('the server lost this job'))
    await tick()
    expect(onFinished).toHaveBeenCalledTimes(1)
    expect(onFinished.mock.calls[0][0]).toMatchObject({ result: RESULT })
    expect(batch.getSnapshot().items[1]).toMatchObject({ status: 'failed', error: 'the server lost this job' })
  })

  it('finishes with the elapsed time and the mean seconds per image for the mode', async () => {
    const { batch, calls, timing, advance } = setup(['a.jpg', 'b.jpg'], { useDiffusion: true })
    advance(9000)
    calls[0].done(10)
    calls[1].done(14)
    await tick()
    expect(batch.getSnapshot()).toMatchObject({ state: 'finished', startedAt: 1000, finishedAt: 10000 })
    expect(timing.getSnapshot()).toEqual({ diffusion: 12 })
  })

  it('pauses before the next image and resumes', async () => {
    const { batch, calls } = setup()
    batch.pause()
    calls[0].done()
    await tick()
    expect(calls).toHaveLength(2)
    expect(batch.getSnapshot().state).toBe('paused')
    batch.resume()
    expect(calls).toHaveLength(3)
    expect(batch.getSnapshot().state).toBe('running')
  })

  it('cancels the images not started and finishes when the running ones come back', async () => {
    const { batch, calls } = setup()
    batch.cancelRest()
    expect(statuses(batch)).toEqual(['queued', 'queued', 'cancelled'])
    expect(batch.getSnapshot().state).toBe('running')
    calls[0].done()
    calls[1].done()
    await tick()
    expect(calls).toHaveLength(2)
    expect(batch.getSnapshot().state).toBe('finished')
  })

  it('cancelling while paused with nothing on the server finishes at once', async () => {
    const { batch, calls } = setup(['a.jpg', 'b.jpg', 'c.jpg'])
    batch.pause()
    calls[0].done()
    calls[1].done()
    await tick()
    batch.cancelRest()
    expect(batch.getSnapshot().state).toBe('finished')
  })

  it('reset goes back to idle', async () => {
    const { batch, calls } = setup(['a.jpg'])
    calls[0].done(4)
    await tick()
    batch.reset()
    expect(batch.getSnapshot()).toMatchObject({ items: [], state: 'idle', startedAt: null })
  })

  it('refuses a new start or a reset while images are out', () => {
    const { batch, calls } = setup(['a.jpg'])
    batch.reset()
    batch.start({ photos: [photo('z.jpg')], look: rain, labelsFor: () => undefined, useDiffusion: false })
    expect(batch.getSnapshot().items.map((i) => i.file.name)).toEqual(['a.jpg'])
    expect(calls).toHaveLength(1)
  })

  it('tells subscribers about every change', () => {
    const { batch } = setup(['a.jpg'])
    const listener = vi.fn()
    const stop = batch.subscribe(listener)
    batch.pause()
    expect(listener).toHaveBeenCalledTimes(1)
    stop()
    batch.resume()
    expect(listener).toHaveBeenCalledTimes(1)
  })
})
