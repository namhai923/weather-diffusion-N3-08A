import type { Weather } from '../../api/client'
import i18n from '../../i18n/i18n'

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

// "Rain on top", "Snow on top", "Fog on top", else "Weather on top"
export const physicsLabel = (precip: Precip) => i18n.t(`steps.physics.${precip ?? 'other'}`)
