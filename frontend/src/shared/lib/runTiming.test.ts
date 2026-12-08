import { describe, expect, it, vi } from 'vitest'
import { createRunTiming, estimate, formatDuration } from './runTiming'

describe('run timing', () => {
  it('uses the typical time until a run is measured, then the last measured time per mode', () => {
    const timing = createRunTiming()
    expect(estimate(timing.getSnapshot(), 'preview')).toMatchObject({ seconds: 3, measured: false })
    timing.record('preview', 4.2)
    expect(estimate(timing.getSnapshot(), 'preview')).toEqual({ seconds: 4.2, measured: true, note: 'from your last run' })
    expect(estimate(timing.getSnapshot(), 'diffusion')).toMatchObject({ seconds: 15, measured: false })
  })

  it('ignores a run without a time and tells subscribers about a new one', () => {
    const timing = createRunTiming()
    const listener = vi.fn()
    timing.subscribe(listener)
    timing.record('preview', 0)
    expect(listener).not.toHaveBeenCalled()
    timing.record('diffusion', 12)
    expect(listener).toHaveBeenCalledTimes(1)
  })

  it('formats durations', () => {
    expect(formatDuration(40)).toBe('40 s')
    expect(formatDuration(720)).toBe('12 min')
    expect(formatDuration(3900)).toBe('1 h 5 min')
  })
})
