import { useTranslation } from 'react-i18next'
import { WeatherIcon } from '../../../shared/ui/icons/icons'
import type { WeatherIconName } from '../../../shared/lib/presets'

// "Every kind of weather": two rows of the app's weather and time chips sliding past, opposite
// ways. Each row is drawn twice so the loop has no seam; the copy is hidden from screen readers.
// The second item is the chip's name under landing.marquee.looks.
const LOOKS: [WeatherIconName, string][] = [
  ['clear', 'clear'],
  ['partly-cloudy', 'partlyCloudy'],
  ['overcast', 'overcast'],
  ['wet', 'drizzle'],
  ['heavy-rain', 'heavyRain'],
  ['rain', 'stormFog'],
  ['fog', 'denseFog'],
  ['snow', 'snowfall'],
  ['clear', 'day'],
  ['dusk', 'goldenHour'],
  ['dusk', 'dusk'],
  ['night', 'night'],
]

function Row({ looks, reverse }: { looks: [WeatherIconName, string][]; reverse?: boolean }) {
  const { t } = useTranslation()
  return (
    <div className={`lp-mrow${reverse ? ' rev' : ''}`}>
      {[0, 1].map((copy) => (
        <ul key={copy} className="lp-mlist" aria-hidden={copy === 1 || undefined}>
          {looks.map(([icon, name]) => (
            <li key={name} className="lp-chip">
              <WeatherIcon name={icon} size={34} />
              {t(`landing.marquee.looks.${name}`)}
            </li>
          ))}
        </ul>
      ))}
    </div>
  )
}

export function WeatherMarquee() {
  const { t } = useTranslation()
  return (
    <section className="lp-marquee" id="lp-weathers" aria-labelledby="lp-marquee-title">
      <h2 id="lp-marquee-title">{t('landing.marquee.title')}</h2>
      <p>{t('landing.marquee.lead')}</p>
      <Row looks={LOOKS} />
      <Row looks={[...LOOKS.slice(6), ...LOOKS.slice(0, 6)]} reverse />
    </section>
  )
}
