import { describe, expect, it } from 'vitest'
import { makeItem, type NewReviewItem } from './review'
import { createReviewQueue, memoryStore, type ReviewStore } from './reviewQueue'

const fields = (name: string): NewReviewItem => ({
  sourceName: `${name}.jpg`,
  source: new Blob(['x']),
  weather: { cloudiness: 0, precipitation: 80, fog_density: 0, wetness: 80, snow: 0, sun_altitude_angle: 45, seed: 42, source_timeofday: 'daytime' },
  weatherId: 'rain',
  weatherName: 'Rainy',
  useDiffusion: false,
  labels: [],
  result: { image: 'AAAA', meta: {} },
})

const names = (store: ReviewStore) => store.all().then((all) => all.map((i) => i.sourceName).sort())

describe('review queue', () => {
  it('loads the saved items and keeps one added before the load finished', async () => {
    const store = memoryStore()
    await store.put(makeItem(fields('saved')))
    const queue = createReviewQueue(store)
    expect(queue.getSnapshot().loaded).toBe(false)
    queue.add(fields('early'))
    await queue.ready
    const snap = queue.getSnapshot()
    expect(snap.loaded).toBe(true)
    expect(snap.items.map((i) => i.sourceName)).toEqual(['saved.jpg', 'early.jpg'])
  })

  it('saves every add, update and remove, and tells subscribers', async () => {
    const store = memoryStore()
    const queue = createReviewQueue(store)
    await queue.ready
    let calls = 0
    const stop = queue.subscribe(() => calls++)
    const a = queue.add(fields('a'))
    const b = queue.add(fields('b'))
    queue.update(a.id, { decision: 'keep' })
    await Promise.resolve()
    expect((await store.all()).find((i) => i.id === a.id)?.decision).toBe('keep')
    queue.remove([b.id])
    await Promise.resolve()
    expect(await names(store)).toEqual(['a.jpg'])
    expect(calls).toBe(4)
    stop()
    queue.remove([a.id])
    expect(calls).toBe(4)
  })

  it('keeps working in memory when the browser cannot save', async () => {
    const broken: ReviewStore = {
      all: async () => [],
      put: async () => {
        throw new Error('quota exceeded')
      },
      remove: async () => {},
    }
    const queue = createReviewQueue(broken)
    await queue.ready
    queue.add(fields('a'))
    await new Promise((r) => setTimeout(r))
    const snap = queue.getSnapshot()
    expect(snap.items).toHaveLength(1)
    expect(snap.storageError).toBe('Could not save in this browser: quota exceeded')
  })

  it('is loaded with an error when the saved items cannot be read', async () => {
    const queue = createReviewQueue({ ...memoryStore(), all: () => Promise.reject(new Error('blocked')) })
    await queue.ready
    expect(queue.getSnapshot()).toMatchObject({ loaded: true, storageError: 'Could not save in this browser: blocked' })
  })
})
