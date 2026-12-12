// The review queue: every generated image sent to review, with the reviewer's call on it.
// It loads what this browser saved (IndexedDB) and saves every change, so a reload keeps the
// reviewer's work. A failed save is shown, never thrown: the queue keeps working in memory.
// It lives outside React (one per app, made by the shell); views read it with useReviewQueue.
import { useSyncExternalStore } from 'react'
import i18n from '../../../shared/i18n/i18n'
import { makeItem, type NewReviewItem, type ReviewItem } from './review'

export type ReviewQueueSnapshot = {
  items: ReviewItem[]
  loaded: boolean // the saved items are in (or loading failed)
  storageError: string | null
}

export type ReviewQueue = ReturnType<typeof createReviewQueue>

export function createReviewQueue(store: ReviewStore = browserStore()) {
  let snap: ReviewQueueSnapshot = { items: [], loaded: false, storageError: null }
  const listeners = new Set<() => void>()
  const set = (patch: Partial<ReviewQueueSnapshot>) => {
    snap = { ...snap, ...patch }
    listeners.forEach((l) => l())
  }
  const fail = (e: unknown) => set({ storageError: i18n.t('review.storageError', { error: e instanceof Error ? e.message : String(e) }) })

  const ready: Promise<void> = store
    .all()
    // keep anything added before the load finished
    .then((saved) => set({ items: [...saved, ...snap.items.filter((i) => !saved.some((s) => s.id === i.id))] }))
    .catch(fail)
    .finally(() => set({ loaded: true }))

  return {
    getSnapshot: () => snap,
    subscribe(listener: () => void) {
      listeners.add(listener)
      return () => void listeners.delete(listener)
    },
    ready, // resolves once the saved items are loaded (or loading failed)

    add(fields: NewReviewItem): ReviewItem {
      const item = makeItem(fields)
      set({ items: [...snap.items, item] })
      store.put(item).catch(fail)
      return item
    },
    update(id: string, patch: Partial<ReviewItem>) {
      let changed: ReviewItem | undefined
      set({ items: snap.items.map((i) => (i.id === id ? (changed = { ...i, ...patch }) : i)) })
      if (changed) store.put(changed).catch(fail)
    },
    // puts removed items back as they were (undo of a remove)
    restore(back: ReviewItem[]) {
      const fresh = back.filter((b) => !snap.items.some((i) => i.id === b.id))
      set({ items: [...snap.items, ...fresh] })
      fresh.forEach((item) => store.put(item).catch(fail))
    },
    remove(ids: string[]) {
      set({ items: snap.items.filter((i) => !ids.includes(i.id)) })
      store.remove(ids).catch(fail)
    },
  }
}

export function useReviewQueue(queue: ReviewQueue): ReviewQueueSnapshot {
  return useSyncExternalStore(queue.subscribe, queue.getSnapshot)
}

// ---- storage --------------------------------------------------------------------------

export type ReviewStore = {
  all(): Promise<ReviewItem[]>
  put(item: ReviewItem): Promise<void>
  remove(ids: string[]): Promise<void>
}

export function memoryStore(): ReviewStore {
  const map = new Map<string, ReviewItem>()
  return {
    all: async () => [...map.values()],
    put: async (item) => void map.set(item.id, item),
    remove: async (ids) => ids.forEach((id) => map.delete(id)),
  }
}

const DB = 'weathergen'
const STORE = 'review'

const done = <T>(req: IDBRequest<T>) =>
  new Promise<T>((resolve, reject) => {
    req.onsuccess = () => resolve(req.result)
    req.onerror = () => reject(req.error)
  })

// IndexedDB, one record per item (the photo stays a Blob). Falls back to memory where
// IndexedDB is missing or blocked (tests, some private windows).
export function browserStore(): ReviewStore {
  if (typeof indexedDB === 'undefined') return memoryStore()
  let db: Promise<IDBDatabase> | null = null
  const open = () => {
    db ??= new Promise((resolve, reject) => {
      const req = indexedDB.open(DB, 1)
      req.onupgradeneeded = () => req.result.createObjectStore(STORE, { keyPath: 'id' })
      req.onsuccess = () => resolve(req.result)
      req.onerror = () => reject(req.error)
    })
    return db
  }
  const store = async (mode: IDBTransactionMode) => (await open()).transaction(STORE, mode).objectStore(STORE)
  return {
    all: async () => done((await store('readonly')).getAll() as IDBRequest<ReviewItem[]>),
    put: async (item) => void (await done((await store('readwrite')).put(item))),
    remove: async (ids) => {
      const s = await store('readwrite')
      await Promise.all(ids.map((id) => done(s.delete(id))))
    },
  }
}
