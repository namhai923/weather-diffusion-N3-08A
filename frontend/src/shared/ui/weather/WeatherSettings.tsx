import { useState, type CSSProperties, type ReactNode } from 'react'
import type { SourceTimeOfDay, Weather } from '../../api/client'
import { ClockIcon, WeatherIcon, type WeatherIconName } from '../icons/icons'
import { useMenu } from '../menu/useMenu'
import '../menu/Menu.css'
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
  // pressed by the person: one orange ring bursts out, also when the chip was already on
  // (a click reaches the radio from its label and from arrow keys; not when on from the start)
  const [burst, setBurst] = useState(0)
  return (
    <label className="chip">
      <input
        className="visually-hidden"
        type="radio"
        name={name}
        checked={on}
        onChange={onPick}
        onClick={() => setBurst((n) => n + 1)}
      />
      <WeatherIcon name={icon} size={24} />
      {label}
      {burst > 0 && <span key={burst} className="chip-burst" aria-hidden="true" onAnimationEnd={() => setBurst(0)} />}
    </label>
  )
}

// The weather of the output, the same card in single and batch mode: a weather (only the
// weather sliders) and a time of day (only the sun altitude), then Fine-tune for the sliders.
// No weather chip is on once a slider is moved.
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
      <details className="more smooth">
        <summary>Fine-tune{!preset && <span className="custom-tag">custom</span>}</summary>
        <div className="sliders">
          {SLIDERS.map((s) => (
            <div key={s.key} className="slider">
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
                className="filled"
                style={{ '--fill': `${weather[s.key]}%` } as CSSProperties}
                onChange={(e) => set({ [s.key]: Number(e.target.value) })}
              />
            </div>
          ))}
        </div>
      </details>
      {children}
    </section>
  )
}

// Short names on the pill ("Taken at Auto"); the menu keeps the long ones.
const SHORT_TIME: Record<SourceTimeOfDay, string> = { auto: 'Auto', daytime: 'Day', 'dawn/dusk': 'Dusk', night: 'Night' }

// When the source photo was taken, under the photo in single and batch. "Auto" lets the server
// detect it (CLIP); the others overrule the detection. A pill like "+ Labels" beside it, with
// the label inside, and the same menu (useMenu). `detected` = what the server found for an
// Auto run ("day"), shown as "Auto · day".
export function PhotoTimeField({
  label = 'Taken at',
  value,
  onChange,
  disabled = false,
  detected,
}: {
  label?: string
  value: SourceTimeOfDay
  onChange: (value: SourceTimeOfDay) => void
  disabled?: boolean
  detected?: string | null
}) {
  const menu = useMenu()
  const found = value === 'auto' && detected ? ` · ${detected}` : ''
  return (
    <span className="photo-time-box menu-box" ref={menu.box}>
      <button
        ref={menu.button}
        type="button"
        className="secondary photo-time"
        disabled={disabled}
        {...menu.buttonProps}
        onClick={menu.toggle}
      >
        <ClockIcon />
        {label} <small>{SHORT_TIME[value] + found}</small>
      </button>
      {menu.open && (
        <span {...menu.menuProps} aria-label={label}>
          {SOURCE_TIMES.map((t) => (
            <button
              key={t.value}
              type="button"
              role="menuitemradio"
              aria-checked={t.value === value}
              onClick={() => {
                menu.close()
                onChange(t.value)
              }}
            >
              {t.label}
              {t.value === 'auto' && detected && <> <small>· {detected}</small></>}
            </button>
          ))}
        </span>
      )}
    </span>
  )
}
