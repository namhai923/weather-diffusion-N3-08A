import { useSyncExternalStore } from 'react'

const supported = () => typeof window !== 'undefined' && typeof window.matchMedia === 'function'

// Does the window match this media query? Follows changes (a turned tablet, a resized window).
export function useMedia(query: string): boolean {
  return useSyncExternalStore(
    (change) => {
      if (!supported()) return () => {}
      const list = matchMedia(query)
      list.addEventListener?.('change', change)
      return () => list.removeEventListener?.('change', change)
    },
    () => supported() && matchMedia(query).matches,
  )
}
