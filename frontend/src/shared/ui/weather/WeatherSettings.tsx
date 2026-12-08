import type { ReactNode } from 'react'
import type { SourceTimeOfDay, Weather } from '../../api/client'
import { WeatherIcon, type WeatherIconName } from '../icons'
import { TIMES_OF_DAY, WEATHERS, matchingWeather, timeOfDay } from '../../lib/presets'
import './WeatherSettings.css'

type NumericKey = { [K in keyof Weather]: Weather[K] extends number ? K : never }[keyof Weather]
type Slider = { key: NumericKey; label: string; icon: WeatherIconName }

// Same names and ranges (0-100) as CARLA WeatherParameters; snow is the generator's extra
// slider. The sun is the time-of-day choice instead (see TIMES_OF_DAY).
const SLIDERS: Slider[] = [
  { key: 'cloudiness', label: 'Cloudiness', icon: 'overcast' },
  { key: 'precipitation', label: 'Precipitation', icon: 'rain' },
  { key: 'fog_density', label: 'Fog density', icon: 'fog' },
  { key: 'wetness', label: 'Wetness', icon: 'wet' },
  { key: 'snow', label: 'Snow', icon: 'snow' },
]

// "Auto" lets the server detect it (CLIP); the others overrule the detection.
const SOURCE_TIMES: { value: SourceTimeOfDay; label: string }[] = [
  { value: 'auto', label: 'Auto-detect' },
  { value: 'daytime', label: 'Day' },
  { value: 'dawn/dusk', label: 'Dusk' },
  { value: 'night', label: 'Night' },
]

function Chip({
  name,
  on,
  icon,
  label,
  onPick,
}: {
  name: string
  on: boolean
  icon: WeatherIconName
  label: string
  onPick: () => void
}) {
  return (
    <label className="chip">
      <input className="visually-hidden" type="radio" name={name} checked={on} onChange={onPick} />
      <WeatherIcon name={icon} size={24} />
      {label}
    </label>
  )
}

// The weather of the output, the same card in single and batch mode: a weather (only the
// weather sliders) and a time of day (only the sun altitude), then Fine-tune for the sliders,
// the source photo's time and the seed. No weather chip is on once a slider is moved.
// `name` keeps the radio groups of the two views apart.
export function WeatherSettings({
  name,
  weather,
  onChange,
  children,
}: {
  name: string
  weather: Weather
  onChange: (w: Weather) => void
  children?: ReactNode
}) {
  const preset = matchingWeather(weather)
  const time = timeOfDay(weather.sun_altitude_angle)
  const set = (patch: Partial<Weather>) => onChange({ ...weather, ...patch })
  return (
    <section className="card weather-card" aria-label="Weather">
      <fieldset className="chip-group">
        <legend>Weather</legend>
        <div className="chip-row">
          {WEATHERS.map((p) => (
            <Chip
              key={p.id}
              name={`${name}-weather`}
              on={preset?.id === p.id}
              icon={p.icon}
              label={p.label}
              onPick={() => set(p.values)}
            />
          ))}
        </div>
      </fieldset>
      <fieldset className="chip-group">
        <legend>Time of day</legend>
        <div className="chip-row">
          {TIMES_OF_DAY.map((t) => (
            <Chip
              key={t.id}
              name={`${name}-time`}
              on={time === t.id}
              icon={t.icon}
              label={t.label}
              onPick={() => set({ sun_altitude_angle: t.altitude })}
            />
          ))}
        </div>
      </fieldset>
      <details className="more">
        <summary>Fine-tune{!preset && <span className="custom-tag">custom</span>}</summary>
        <div className="sliders">
          {SLIDERS.map((s) => (
            <label key={s.key} className="slider">
              <span className="slider-head">
                <WeatherIcon name={s.icon} size={24} />
                <span>{s.label}</span>
                <b>{weather[s.key]}</b>
              </span>
              <input
                type="range"
                aria-label={s.label}
                min={0}
                max={100}
                value={weather[s.key]}
                onChange={(e) => set({ [s.key]: Number(e.target.value) })}
              />
            </label>
          ))}
        </div>
        <label className="field inline">
          <span>Photo taken at</span>
          <select
            aria-label="Photo taken at"
            value={weather.source_timeofday}
            onChange={(e) => set({ source_timeofday: e.target.value as SourceTimeOfDay })}
          >
            {SOURCE_TIMES.map((t) => (
              <option key={t.value} value={t.value}>
                {t.label}
              </option>
            ))}
          </select>
        </label>
        <label className="field inline">
          <span>Seed</span>
          <input
            type="number"
            aria-label="Seed"
            min={0}
            value={weather.seed}
            onChange={(e) => set({ seed: Number(e.target.value) })}
          />
        </label>
      </details>
      {children}
    </section>
  )
}
