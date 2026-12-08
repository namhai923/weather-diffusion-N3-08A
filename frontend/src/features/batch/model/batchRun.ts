// The batch run: many photos in one weather, run as Generation runs, two at a time. It owns
// the items, the queue and pause / resume / cancel the rest; a finished batch records its mean
// time per image in the run timing.
// It lives outside React; the view reads it with useBatchRun and only renders.
import { useSyncExternalStore } from 'react'
import type { LabeledBox } from '../../../shared/api/client'
import { failureText, runGeneration, type FinishedRun } from '../../../shared/api/run'
import type { Look, Mode } from '../../../shared/lib/presets'
import type { RunTiming } from '../../../shared/lib/runTiming'
import type { BatchItem } from './batch'

// Two jobs in flight: the next one waits in the server's queue, so the GPU never idles
// between images. More would only make the queue longer.
export const IN_FLIGHT = 2

export type RunState = 'idle' | 'running' | 'paused' | 'finished'

export type BatchRunSnapshot = {
  items: BatchItem[]
  state: RunState
  startedAt: number | null // ms
  finishedAt: number | null // ms, when the last image came back
}

export type BatchPlan = {
  photos: File[]
  look: Look // one weather for the whole batch
  labelsFor: (photoName: string) => LabeledBox[] | undefined // undefined: no labels for this photo
  useDiffusion: boolean
}

export type BatchRunOptions = {
  onFinished?: (run: FinishedRun) => void // each image that came back (the app sends it to review)
  timing?: RunTiming // gets the mean seconds per image when the batch finishes
  run?: typeof runGeneration // tests pass a fake
  inFlight?: number
  now?: () => number
}

export type BatchRun = ReturnType<typeof createBatchRun>

export function createBatchRun({ onFinished, timing, run = runGeneration, inFlight: limit = IN_FLIGHT, now = Date.now }: BatchRunOptions = {}) {
  let snap: BatchRunSnapshot = { items: [], state: 'idle', startedAt: null, finishedAt: null }
  const listeners = new Set<() => void>()
  let inFlight = 0
  let paused = false
  let mode: Mode = 'preview'
  let finishedHandler = onFinished

  function set(fields: Partial<BatchRunSnapshot>) {
    snap = { ...snap, ...fields }
    listeners.forEach((l) => l())
  }

  function patch(key: string, fields: Partial<BatchItem>) {
    set({ items: snap.items.map((i) => (i.key === key ? { ...i, ...fields } : i)) })
  }

  function pump() {
    while (inFlight < limit && !paused) {
      const next = snap.items.find((i) => i.status === 'waiting')
      if (!next) break
      inFlight++
      void runItem(next)
    }
    if (inFlight === 0 && snap.state !== 'idle' && !snap.items.some((i) => i.status === 'waiting')) finish()
  }

  function finish() {
    const times = snap.items.filter((i) => i.status === 'done' && i.seconds !== null).map((i) => i.seconds!)
    if (times.length) timing?.record(mode, times.reduce((a, b) => a + b, 0) / times.length)
    set({ state: 'finished', finishedAt: now() })
  }

  async function runItem(item: BatchItem) {
    patch(item.key, { status: 'queued' })
    try {
      const done = await run(
        { file: item.file, weather: item.look.weather, useDiffusion: mode === 'diffusion', labels: item.boxes },
        ({ job, legacy }) =>
          patch(
            item.key,
            legacy
              ? { job: null, status: 'running', seconds: null }
              : { job, status: job.status === 'queued' ? 'queued' : 'running', seconds: job.elapsed_s },
          ),
      )
      patch(item.key, { status: 'done', result: done.result, job: null, seconds: done.seconds })
      // every finished image goes to the review queue; the human makes the last call
      finishedHandler?.(done)
    } catch (e) {
      patch(item.key, { status: 'failed', error: failureText(e), job: null })
    } finally {
      inFlight--
      pump()
    }
  }

  return {
    getSnapshot: () => snap,
    subscribe(listener: () => void) {
      listeners.add(listener)
      return () => void listeners.delete(listener)
    },
    // the app may hand over a new review hand-off later (a new callback per render)
    setOnFinished(handler: ((run: FinishedRun) => void) | undefined) {
      finishedHandler = handler
    },

    start({ photos, look, labelsFor, useDiffusion }: BatchPlan) {
      if (snap.state === 'running' || snap.state === 'paused') return
      const items: BatchItem[] = photos.map((file, n) => {
        const boxes = labelsFor(file.name)
        return {
          key: `${n}:${look.id}`,
          file,
          look,
          boxes: boxes ?? [],
          hasLabels: boxes !== undefined,
          status: 'waiting',
          job: null,
          result: null,
          error: null,
          seconds: null,
        }
      })
      paused = false
      mode = useDiffusion ? 'diffusion' : 'preview'
      set({ items, state: 'running', startedAt: now(), finishedAt: null })
      pump()
    },

    pause() {
      if (snap.state !== 'running') return
      paused = true
      set({ state: 'paused' })
    },

    resume() {
      if (snap.state !== 'paused') return
      paused = false
      set({ state: 'running' })
      pump()
    },

    // the images not started yet are cancelled; the ones on the server finish
    cancelRest() {
      if (snap.state !== 'running' && snap.state !== 'paused') return
      paused = false
      set({ items: snap.items.map((i) => (i.status === 'waiting' ? { ...i, status: 'cancelled' } : i)), state: 'running' })
      if (inFlight === 0) finish()
    },

    // back to the import card. Not while images are out, so no late
    // reply can land in a new batch (start refuses while running too).
    reset() {
      if (snap.state === 'running' || snap.state === 'paused') return
      set({ items: [], state: 'idle', startedAt: null, finishedAt: null })
    },
  }
}

export function useBatchRun(batch: BatchRun): BatchRunSnapshot {
  return useSyncExternalStore(batch.subscribe, batch.getSnapshot)
}
