import type { MouseEvent } from 'react'
import { useTranslation } from 'react-i18next'
import { Logo } from '../icons/icons'
import { LanguageSwitch } from '../language/LanguageSwitch'
import { PageLink } from '../pageLink/PageLink'
import { SectionLinks, type PageSection } from './SectionLinks'
import './SiteHeader.css'

const GITHUB = 'https://github.com/namhai923/weather-diffusion-N3-08A'

type Page = { href: string; onGo: () => void }

// The top bar of the site's pages outside the app (landing page, report): logo, Report, GitHub,
// Open the app, and the EN / VI switch; `sections` adds links to the parts of a long page (the
// landing page). `onBrand` is the logo's plain click (the landing page glides to its top, the
// report goes home); `current` marks the page shown.
export function SiteHeader({
  home,
  onBrand,
  report,
  app,
  current,
  sections,
}: {
  home: string
  onBrand: () => void
  report: Page
  app: Page
  current?: 'report'
  sections?: readonly PageSection[]
}) {
  const { t } = useTranslation()
  const brand = (e: MouseEvent<HTMLAnchorElement>) => {
    if (e.button !== 0 || e.metaKey || e.ctrlKey || e.shiftKey || e.altKey) return
    e.preventDefault()
    onBrand()
  }
  return (
    <header className={sections?.length ? 'site-head site-head-sections' : 'site-head'}>
      <a className="site-brand" href={home} aria-label={t('site.home')} onClick={brand}>
        <Logo />
        WeatherGen
      </a>
      {sections?.length ? <SectionLinks sections={sections} /> : null}
      <LanguageSwitch className="site-lang" />
      <PageLink className="site-cell site-report" href={report.href} onGo={report.onGo} current={current === 'report'}>
        {t('site.report')}
      </PageLink>
      <a className="site-cell site-gh" href={GITHUB} target="_blank" rel="noreferrer">
        GitHub
        <span className="site-arrow" aria-hidden="true">
          ↗
        </span>
      </a>
      <PageLink className="site-cell site-open" href={app.href} onGo={app.onGo}>
        {t('site.openApp')}
        <span className="site-arrow" aria-hidden="true">
          →
        </span>
      </PageLink>
    </header>
  )
}
