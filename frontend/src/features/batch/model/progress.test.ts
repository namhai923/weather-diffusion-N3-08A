import { describe, expect, it } from 'vitest'
import { job, verification } from '../../../shared/api/fakeServer'
import { checkNote } from '../../../shared/lib/checkNote'
import { jobShare, perHour } from './progress'

describe('checkNote', () => {
  const car = (kept: boolean) => ({ index: 0, category: 'car', size: 'small', box: [0, 0, 9, 9], kept }) as never

  it('says what was lost first', () => {
    expect(checkNote(verification({ decision: 'review', objects: [car(false), car(true)], weather_ok: false }))).toBe('1 small car lost')
  })

  it('explains a review with every label kept', () => {
    expect(checkNote(verification({ decision: 'review', objects: [car(true)], weather_ok: false }))).toBe('weather too weak')
    expect(checkNote(verification({ decision: 'review', objects: [], weather_ok: null, reasons: ['nothing to check'] }))).toBe('nothing to check')
  })

  it('says a pass kept everything', () => {
    expect(checkNote(verification({ decision: 'pass', objects: [], reasons: [], baseline: 5, kept: 5, weather_ok: true, label_source: 'labels' }))).toBe('all 5 labels kept')
    expect(checkNote(verification({ decision: 'pass', objects: [], reasons: [], baseline: 1, kept: 1, weather_ok: true, label_source: 'labels' }))).toBe('1 label kept')
  })
})

describe('jobShare', () => {
  it('counts finished steps and the diffusion steps in between, not the skipped ones', () => {
    expect(jobShare(null)).toBe(0)
    const step = (id: string, state: string) => ({ id, label: id, state, seconds: null }) as never
    const steps = [step('depth', 'done'), step('diffusion', 'running'), step('check', 'skipped')]
    expect(jobShare(job({ steps, diffusion: { step: 5, steps: 10 } }))).toBe(0.75)
  })
})

describe('perHour', () => {
  it('rounds the pace', () => {
    expect(perHour(3600 / 4098)).toBe('4,100')
    expect(perHour(8)).toBe('450')
    expect(perHour(50)).toBe('72')
  })
})
