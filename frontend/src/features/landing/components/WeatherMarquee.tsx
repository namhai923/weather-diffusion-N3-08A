import { WeatherIcon } from '../../../shared/ui/icons/icons'
import type { WeatherIconName } from '../../../shared/lib/presets'

// "Every kind of weather": two rows of the app's weather and time chips sliding past, opposite
// ways. Each row is drawn twice so the loop has no seam; the copy is hidden from screen readers.
const LOOKS: [WeatherIconName, string][] = [
  ['clear', 'Clear'],
  ['partly-cloudy', 'Partly cloudy'],
  ['overcast', 'Overcast'],
  ['wet', 'Drizzle'],
  ['heavy-rain', 'Heavy rain'],
  ['rain', 'Storm + fog'],
  ['fog', 'Dense fog'],
  ['snow', 'Snowfall'],
  ['clear', 'Day'],
  ['dusk', 'Golden hour'],
  ['dusk', 'Dusk'],
  ['night', 'Night'],
]

function Row({ looks, reverse }: { looks: [WeatherIconName, string][]; reverse?: boolean }) {
  return (
    <div className={`lp-mrow${reverse ? ' rev' : ''}`}>
      {[0, 1].map((copy) => (
        <ul key={copy} className="lp-mlist" aria-hidden={copy === 1 || undefined}>
          {looks.map(([icon, name]) => (
            <li key={name} className="lp-chip">
              <WeatherIcon name={icon} size={34} />
              {name}
            </li>
          ))}
        </ul>
      ))}
    </div>
  )
}

export function WeatherMarquee() {
  return (
    <section className="lp-marquee" aria-labelledby="lp-marquee-title">
      <h2 id="lp-marquee-title">Every kind of weather</h2>
      <p>Presets to start from, sliders to go further.</p>
      <Row looks={LOOKS} />
      <Row looks={[...LOOKS.slice(6), ...LOOKS.slice(0, 6)]} reverse />
    </section>
  )
}
