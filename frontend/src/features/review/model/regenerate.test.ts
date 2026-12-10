import { describe, expect, it } from 'vitest'
import { verification } from '../../../shared/api/fakeServer'
import { DEFAULT_WEATHER } from '../../../shared/lib/presets'
import { picksFor, pickWeather, suggestedPick } from './regenerate'

const rain = { ...DEFAULT_WEATHER, cloudiness: 90, precipitation: 80 }
const lost = { index: 0, category: 'car', box: [0, 0, 9, 9] as [number, number, number, number], size: 'small' as const, kept: false, iou: null }
const item = (weather: typeof rain, v: Parameters<typeof verification>[0]) => ({
  weather,
  result: { image: '', meta: {}, verification: verification(v) },
})

describe('the quick picks of Regenerate', () => {
  it('turns the weather down or up, with the next seed', () => {
    expect(pickWeather(rain, 'again')).toEqual({ ...rain, seed: 43 })
    expect(pickWeather(rain, 'softer')).toMatchObject({ cloudiness: 63, precipitation: 56, seed: 43 })
    expect(pickWeather(rain, 'stronger')).toMatchObject({ cloudiness: 100, precipitation: 100 })
  })

  it('leaves out what would change nothing', () => {
    expect(picksFor(rain)).toEqual(['again', 'softer', 'stronger'])
    expect(picksFor(DEFAULT_WEATHER)).toEqual(['again'])
    expect(picksFor({ ...DEFAULT_WEATHER, snow: 100 })).toEqual(['again', 'softer'])
  })

  it('suggests the fix for what the check found', () => {
    expect(suggestedPick(item(rain, { objects: [lost] }))).toEqual({ pick: 'softer', why: '1 label lost' })
    expect(suggestedPick(item(rain, { objects: [], weather_ok: false }))).toEqual({ pick: 'stronger', why: 'weather too weak' })
    expect(suggestedPick(item(rain, { objects: [], weather_ok: true }))).toBeNull()
    expect(suggestedPick(item(DEFAULT_WEATHER, { objects: [lost] }))).toBeNull()
  })
})
