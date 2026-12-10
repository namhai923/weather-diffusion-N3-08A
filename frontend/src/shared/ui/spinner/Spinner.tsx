import { WeatherIcon, type WeatherIconName } from '../icons/icons'
import './Spinner.css'

// One weather per turn of the ring (1.6 s), five per loop (8 s); timing lives in App.css.
const SEQUENCE: WeatherIconName[] = ['clear', 'overcast', 'rain', 'snow', 'night']

export function WeatherSpinner() {
  return (
    <div className="spinner" aria-hidden="true">
      <svg className="spinner-ring" width={148} height={148} viewBox="0 0 148 148">
        <circle cx={74} cy={74} r={64} className="spinner-track" />
        <circle cx={74} cy={74} r={64} className="spinner-arc" transform="rotate(-90 74 74)" />
        {/* bead at the tip of the arc (80° past 12 o'clock) */}
        <circle cx={137} cy={62.9} r={7} className="spinner-bead" />
      </svg>
      {SEQUENCE.map((name, i) => (
        <span key={name} className="spinner-icon" style={{ animationDelay: `${-((8 - 1.6 * i) % 8)}s` }}>
          <WeatherIcon name={name} size={76} />
        </span>
      ))}
    </div>
  )
}
