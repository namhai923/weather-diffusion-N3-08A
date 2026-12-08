// The run timing (shared/lib/runTiming) as React state: the estimate for a mode, kept current.
import { useSyncExternalStore } from 'react'
import { estimate, type Estimate, type RunTiming } from '../../lib/runTiming'
import type { Mode } from '../../lib/presets'

export function useEstimate(timing: RunTiming, mode: Mode): Estimate {
  return estimate(useSyncExternalStore(timing.subscribe, timing.getSnapshot), mode)
}
