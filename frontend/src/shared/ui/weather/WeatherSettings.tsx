import { useState, type CSSProperties, type ReactNode } from 'react'
import { useTranslation } from 'react-i18next'
import type { SourceTimeOfDay, Weather } from '../../api/client'
import { ClockIcon, WeatherIcon, type WeatherIconName } from '../icons/icons'
import { useMenu } from '../menu/useMenu'
import '../menu/Menu.css'
import { TIMES_OF_DAY, WEATHERS, matchingWeather, timeOfDay } from '../../lib/presets'
import './WeatherSettings.css'

type NumericKey = { [K in keyof Weather]: Weather[K] extends number ? K : never }[keyof Weather]
type Slider = { key: NumericKey; icon: WeatherIconName } // its name: weather.slider.{key}

// Same names and ranges (0-100) as CARLA WeatherParameters; snow is the generator's extra
// slider. The sun is the time-of-day choice instead (see TIMES_OF_DAY).
const SLIDERS: Slider[] = [
  { key: 'cloudiness', icon: 'overcast' },
  { key: 'precipitation', icon: 'rain' },
  { key: 'fog_density', icon: 'fog' },
  { key: 'wetness', icon: 'wet' },
  { key: 'snow', icon: 'snow' },
]

// "Auto" lets the server detect it (CLIP); the others overrule the detection. `name`: the key of
// its words in weather.sourceTime (long, in the menu) and weather.sourceTimeShort (on the pill).
const SOURCE_TIMES: { value: SourceTimeOfDay; name: string }[] = [
  { value: 'auto', name: 'auto' },
  { value: 'daytime', name: 'daytime' },
  { value: 'dawn/dusk', name: 'dusk' },
  { value: 'night', name: 'night' },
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
  const { t } = useTranslation()
  return (
    <section className="card weather-card" aria-label={t('weather.title')}>
      <fieldset className="chip-group">
        <legend>{t('weather.title')}</legend>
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
        <legend>{t('weather.timeOfDay')}</legend>
        <div className="chip-row">
          {TIMES_OF_DAY.map((tod) => (
            <Chip
              key={tod.id}
              name={`${name}-time`}
              on={time === tod.id}
              icon={tod.icon}
              label={tod.label}
              onPick={() => set({ sun_altitude_angle: tod.altitude })}
            />
          ))}
        </div>
      </fieldset>
      <details className="more smooth">
        <summary>
          {t('weather.fineTune')}
          {!preset && <span className="custom-tag">{t('weather.customTag')}</span>}
        </summary>
        <div className="sliders">
          {SLIDERS.map((s) => (
            <div key={s.key} className="slider">
              <span className="slider-head">
                <WeatherIcon name={s.icon} size={24} />
                <span>{t(`weather.slider.${s.key}`)}</span>
                <b>{weather[s.key]}</b>
              </span>
              <input
                type="range"
                aria-label={t(`weather.slider.${s.key}`)}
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
const nameOf = (value: SourceTimeOfDay) => SOURCE_TIMES.find((s) => s.value === value)?.name ?? value

// When the source photo was taken, under the photo in single and batch. "Auto" lets the server
// detect it (CLIP); the others overrule the detection. A pill like "+ Labels" beside it, with
// the label inside, and the same menu (useMenu). `detected` = what the server found for an
// Auto run ("day"), shown as "Auto · day".
export function PhotoTimeField({
  label,
  value,
  onChange,
  disabled = false,
  detected,
}: {
  label?: string // default "Taken at"
  value: SourceTimeOfDay
  onChange: (value: SourceTimeOfDay) => void
  disabled?: boolean
  detected?: string | null
}) {
  const menu = useMenu()
  const { t } = useTranslation()
  const name = label ?? t('weather.takenAt')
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
        {name} <small>{t(`weather.sourceTimeShort.${nameOf(value)}`) + found}</small>
      </button>
      {menu.open && (
        <span {...menu.menuProps} aria-label={name}>
          {SOURCE_TIMES.map((s) => (
            <button
              key={s.value}
              type="button"
              role="menuitemradio"
              aria-checked={s.value === value}
              onClick={() => {
                menu.close()
                onChange(s.value)
              }}
            >
              {t(`weather.sourceTime.${s.name}`)}
              {s.value === 'auto' && detected && <> <small>· {detected}</small></>}
            </button>
          ))}
        </span>
      )}
    </span>
  )
}
