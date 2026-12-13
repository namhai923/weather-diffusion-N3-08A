import { useEffect, useState } from 'react'
import { useTranslation } from 'react-i18next'
import { prefersMotion } from '../../../shared/ui/motion/prefersMotion'
import { FeatureCards } from './FeatureCards'
import { Hero } from './Hero'
import { IntroVideo } from './IntroVideo'
import { Loop } from './Loop'
import { SectionNav } from './SectionNav'
import { Story } from './Story'
import { WeatherMarquee } from './WeatherMarquee'
import '../landing.css'

export type LandingPaths = { app: string; batch: string; review: string }

// The landing page at /: what WeatherGen does, in the app's own look (Gumroad's layout).
// The app's addresses come in as `paths`; `onGo` opens one in the page (with a photo dropped
// on the hero, handed to Generate). `preloadApp` fetches the app's code once the page is idle.
export function LandingPage({
  paths,
  onGo,
  preloadApp,
}: {
  paths: LandingPaths
  onGo: (to: string, file?: File) => void
  preloadApp?: () => Promise<unknown>
}) {
  const { t } = useTranslation()
  const [motion] = useState(prefersMotion)

  useEffect(() => {
    const prev = document.title
    document.title = t('landing.documentTitle')
    return () => {
      document.title = prev
    }
  }, [t])

  useEffect(() => {
    if (!preloadApp) return
    const load = () => void preloadApp().catch(() => {}) // loaded again on the visit
    if (typeof requestIdleCallback === 'function') {
      const id = requestIdleCallback(load, { timeout: 4000 })
      return () => cancelIdleCallback(id)
    }
    const id = setTimeout(load, 2000)
    return () => clearTimeout(id)
  }, [preloadApp])

  const open = (to: string) => () => onGo(to)
  return (
    <div className="lp">
      <SectionNav />
      <main>
        <Hero appPath={paths.app} onTry={(file) => onGo(paths.app, file)} />
        <FeatureCards />
        <WeatherMarquee />
        <Story motion={motion} />
        <Loop motion={motion} />
        <IntroVideo appPath={paths.app} onGo={open(paths.app)} />
      </main>

    </div>
  )
}
