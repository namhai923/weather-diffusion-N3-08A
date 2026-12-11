import type { Weather } from '../../api/client'

export type Precip = 'rain' | 'snow' | 'fog' | null

// The weather the physics layer adds: names its step and picks the burst that passes over its
// picture when it comes in (H7).
export function precipOf(w: Weather | undefined): Precip {
  if (!w) return null
  if (w.snow >= 25) return 'snow'
  if (w.precipitation >= 25) return 'rain'
  if (w.fog_density >= 25) return 'fog'
  return null
}

const PHYSICS_LABEL = { rain: 'Rain on top', snow: 'Snow on top', fog: 'Fog on top' } as const

export const physicsLabel = (precip: Precip) => (precip ? PHYSICS_LABEL[precip] : 'Weather on top')
