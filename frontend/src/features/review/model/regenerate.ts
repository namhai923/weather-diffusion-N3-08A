// The quick picks of Regenerate: the same weather again, or turned down or up. Every one takes
// the next seed and the photo's own labels.
import type { Weather } from '../../../shared/api/client'
import i18n from '../../../shared/i18n/i18n'
import type { ReviewItem } from './review'

export type Pick = 'again' | 'softer' | 'stronger'

const FACTOR: Record<Pick, number> = { again: 1, softer: 0.7, stronger: 1.3 }
const SLIDERS = ['cloudiness', 'precipitation', 'fog_density', 'wetness', 'snow'] as const

export function pickWeather(weather: Weather, pick: Pick): Weather {
  const next = { ...weather, seed: weather.seed + 1 }
  for (const s of SLIDERS) next[s] = Math.min(100, Math.round(weather[s] * FACTOR[pick]))
  return next
}

// The picks an image has: without weather (a clear night), or with it all the way up, there is
// nothing to turn.
export function picksFor(weather: Weather): Pick[] {
  const moves = (pick: Pick) => {
    const next = pickWeather(weather, pick)
    return SLIDERS.some((s) => next[s] !== weather[s])
  }
  return (['again', 'softer', 'stronger'] as const).filter((p) => p === 'again' || moves(p))
}

// The pick that answers what the check found: softer for lost labels, stronger for weather
// that does not show. `why` is in the page's language: call it while rendering.
export function suggestedPick(item: Pick_): { pick: Pick; why: string } | null {
  const v = item.result.verification
  if (!v) return null
  const lost = v.objects.filter((o) => !o.kept).length
  const picks = picksFor(item.weather)
  if (lost > 0) return picks.includes('softer') ? { pick: 'softer', why: i18n.t('review.regen.labelsLost', { count: lost }) } : null
  if (v.weather_ok === false && picks.includes('stronger')) return { pick: 'stronger', why: i18n.t('review.regen.weatherWeak') }
  return null
}

type Pick_ = { weather: Weather; result: ReviewItem['result'] }
