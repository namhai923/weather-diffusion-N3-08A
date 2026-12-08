// Run timing: how long one image takes in each mode. Every finished Generation run (single) and
// every finished batch (its mean per image) records its seconds, so single and batch share one
// estimate; before any run the typical time is used. One instance per app (the shell makes it).
import { TYPICAL_SECONDS, type Mode } from './presets'

export type Measured = Partial<Record<Mode, number>> // seconds per image, last measured per mode
export type Estimate = { seconds: number; measured: boolean; note: string }

export type RunTiming = ReturnType<typeof createRunTiming>

export function createRunTiming() {
  let measured: Measured = {}
  const listeners = new Set<() => void>()
  return {
    getSnapshot: () => measured,
    subscribe(listener: () => void) {
      listeners.add(listener)
      return () => void listeners.delete(listener)
    },
    record(mode: Mode, seconds: number) {
      if (!(seconds > 0)) return
      measured = { ...measured, [mode]: seconds }
      listeners.forEach((l) => l())
    },
  }
}

export function estimate(measured: Measured, mode: Mode): Estimate {
  const seconds = measured[mode]
  return seconds
    ? { seconds, measured: true, note: 'from your last run' }
    : { seconds: TYPICAL_SECONDS[mode], measured: false, note: 'typical; the first run after a pause takes longer' }
}

// "40 s", "12 min", "1 h 5 min"
export function formatDuration(seconds: number): string {
  const s = Math.max(1, Math.round(seconds))
  if (s < 60) return `${s} s`
  const m = Math.round(s / 60)
  if (m < 60) return `${m} min`
  return `${Math.floor(m / 60)} h ${m % 60} min`
}
