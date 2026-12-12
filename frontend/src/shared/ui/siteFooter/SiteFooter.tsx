import { useTranslation } from 'react-i18next'
import { Logo } from '../icons/icons'
import { PageLink } from '../pageLink/PageLink'
import './SiteFooter.css'

const GITHUB = 'https://github.com/namhai923/weather-diffusion-N3-08A'

// The foot of the site's pages outside the app (landing page, report).
export function SiteFooter({ report }: { report: { href: string; onGo: () => void } }) {
  const { t } = useTranslation()
  return (
    <footer className="site-foot">
      <div className="site-foot-brand">
        <Logo />
        <b>WeatherGen</b>
        <span>{t('site.tagline')}</span>
      </div>
      <nav aria-label={t('site.project')}>
        <PageLink href={report.href} onGo={report.onGo}>
          {t('site.technicalReport')}
        </PageLink>
        <a href={GITHUB} target="_blank" rel="noreferrer">
          GitHub
        </a>
      </nav>
    </footer>
  )
}
