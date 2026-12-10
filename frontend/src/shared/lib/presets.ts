// Weathers and times of day, the same in single and batch mode. A weather only sets the
// weather sliders; the time of day only sets the sun altitude, so any weather can be made at
// any time. Values follow the backend's WEATHER_PRESETS and TARGET_ALTITUDES
// (backend/weather_gen/weather.py).
import type { Weather } from '../api/client'

// The sliders before any weather or time of day is chosen: clear by day, the photo's own
// time detected by the server.
export const DEFAULT_WEATHER: Weather = {
  cloudiness: 0,
  precipitation: 0,
  fog_density: 0,
  wetness: 0,
  snow: 0,
  sun_altitude_angle: 45,
  seed: 42,
  source_timeofday: 'auto', // the server detects it
}

// The weather icons (shared/ui/icons/icons.tsx draws one per name).
export type WeatherIconName =
  | 'clear'
  | 'partly-cloudy'
  | 'overcast'
  | 'rain'
  | 'heavy-rain'
  | 'fog'
  | 'snow'
  | 'wet'
  | 'dusk'
  | 'night'

type WeatherValues = Pick<Weather, 'cloudiness' | 'precipitation' | 'fog_density' | 'wetness' | 'snow'>

export type WeatherPreset = {
  id: 'clear' | 'rain' | 'fog' | 'snow'
  label: string
  hint: string
  icon: WeatherIconName
  values: WeatherValues
}

export const WEATHERS: WeatherPreset[] = [
  {
    id: 'clear',
    label: 'Clear',
    hint: 'no rain, fog or snow',
    icon: 'clear',
    values: { cloudiness: 0, precipitation: 0, fog_density: 0, wetness: 0, snow: 0 },
  },
  {
    id: 'rain',
    label: 'Rainy',
    hint: 'heavy rain',
    icon: 'rain',
    values: { cloudiness: 90, precipitation: 85, fog_density: 22, wetness: 90, snow: 0 },
  },
  {
    id: 'fog',
    label: 'Foggy',
    hint: 'dense fog',
    icon: 'fog',
    values: { cloudiness: 75, precipitation: 0, fog_density: 80, wetness: 25, snow: 0 },
  },
  {
    id: 'snow',
    label: 'Snowy',
    hint: 'snowfall',
    icon: 'snow',
    values: { cloudiness: 85, precipitation: 0, fog_density: 30, wetness: 45, snow: 80 },
  },
]

// Where a new single image or batch starts: rain by day.
export const START_WEATHER: Weather = { ...DEFAULT_WEATHER, ...WEATHERS[1].values }

// The generator only reads the sun altitude as a time of day (weather.py target_timeofday and
// prompt.py): below -10° night, -10..0° dusk, 0..15° golden hour, else day. Azimuth only moves
// the preview's sun shading, so the app leaves it out (the server defaults it to 0).
export const TIMES_OF_DAY = [
  { id: 'day', label: 'Day', icon: 'clear', altitude: 45 },
  { id: 'golden', label: 'Golden hour', icon: 'partly-cloudy', altitude: 8 },
  { id: 'dusk', label: 'Dusk', icon: 'dusk', altitude: -5 },
  { id: 'night', label: 'Night', icon: 'night', altitude: -25 },
] as const satisfies readonly { id: string; label: string; icon: WeatherIconName; altitude: number }[]

export type TimeOfDay = (typeof TIMES_OF_DAY)[number]['id']

// The time of day an altitude falls in, with the generator's bands.
export function timeOfDay(altitude: number): TimeOfDay {
  if (altitude < -10) return 'night'
  if (altitude < 0) return 'dusk'
  if (altitude < 15) return 'golden'
  return 'day'
}

// The weather preset the sliders match, if any (none once a slider is moved: "custom").
export function matchingWeather(w: Weather): WeatherPreset | undefined {
  return WEATHERS.find((p) => (Object.keys(p.values) as (keyof WeatherValues)[]).every((k) => w[k] === p.values[k]))
}

// A weather at a time of day: what one batch item (or a single run) is made as. The day is the
// default, so it is left out of names: "rain", "rain_night"; "Rainy", "Rainy · Night".
export type Look = { id: string; label: string; icon: WeatherIconName; weather: Weather }

export function look(preset: WeatherPreset, time: TimeOfDay): Look {
  const t = TIMES_OF_DAY.find((x) => x.id === time)!
  const day = time === 'day'
  return {
    id: day ? preset.id : `${preset.id}_${time}`,
    label: day ? preset.label : `${preset.label} · ${t.label}`,
    icon: preset.id === 'clear' ? t.icon : preset.icon,
    weather: { ...DEFAULT_WEATHER, ...preset.values, sun_altitude_angle: t.altitude },
  }
}

// Id and name of any weather, also fine-tuned ones ("custom_night", "Custom · Night").
export function describeWeather(w: Weather): { id: string; label: string } {
  const preset = matchingWeather(w)
  const time = timeOfDay(w.sun_altitude_angle)
  if (preset) return look(preset, time)
  const t = TIMES_OF_DAY.find((x) => x.id === time)!
  return time === 'day' ? { id: 'custom', label: 'Custom' } : { id: `custom_${time}`, label: `Custom · ${t.label}` }
}

// The Look of any weather, also fine-tuned ones (a batch is made as one Look).
export function lookOf(w: Weather): Look {
  const preset = matchingWeather(w)
  const t = TIMES_OF_DAY.find((x) => x.id === timeOfDay(w.sun_altitude_angle))!
  const { id, label } = describeWeather(w)
  return { id, label, icon: preset && preset.id !== 'clear' ? preset.icon : t.icon, weather: w }
}

const clearByDay = (w: Weather) => matchingWeather(w)?.id === 'clear' && timeOfDay(w.sun_altitude_angle) === 'day'

// Clear weather by day changes nothing on a clear-day photo.
export const changesNothing = (w: Weather) => clearByDay(w) && w.source_timeofday === 'daytime'

// What to say under the run button about clear by day: a warning when the photo is a day
// photo, a hint when the server detects the photo's time (it only changes dusk/night photos).
export function clearDayNote(w: Weather): { text: string; warn: boolean } | null {
  if (!clearByDay(w)) return null
  if (w.source_timeofday === 'daytime') return { text: 'Clear by day changes nothing: pick a weather or another time.', warn: true }
  if (w.source_timeofday === 'auto') return { text: 'Clear by day only changes photos taken at dusk or night.', warn: false }
  return null
}

// How the photo's detected look reads in a sentence: "night, rainy".
export function describeSource(s: { timeofday: string; weather: string | null }): string {
  const time = { daytime: 'day', 'dawn/dusk': 'dusk', night: 'night' }[s.timeofday] ?? s.timeofday
  return s.weather ? `${time}, ${s.weather}` : time
}

// Short name of the target weather for titles ("Making it rain…").
export function weatherVerb(w: Weather): string {
  if (w.snow >= 25) return 'Making it snow'
  if (w.precipitation >= 25) return 'Making it rain'
  if (w.fog_density >= 25) return 'Rolling in the fog'
  if (timeOfDay(w.sun_altitude_angle) === 'night') return 'Turning it to night'
  if (timeOfDay(w.sun_altitude_angle) === 'dusk') return 'Setting the sun'
  if (w.cloudiness >= 25 || w.wetness >= 25) return 'Bringing the clouds'
  return 'Painting the weather'
}

// Typical seconds per image until this browser has timed a run of its own.
// Estimate before any run (the server's own estimate, eta_s, takes over once a job runs).
export const TYPICAL_SECONDS = { diffusion: 15, preview: 3 }
export type Mode = keyof typeof TYPICAL_SECONDS
