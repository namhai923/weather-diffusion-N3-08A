import { useEffect, useState, type MouseEvent } from 'react'
import { useTranslation } from 'react-i18next'
import { prefersMotion } from '../../../shared/ui/motion/prefersMotion'

// The landing page's sections, in page order. The link texts are under landing.nav.<key>.
const LANDING_SECTIONS = [
  { id: 'how-it-works', key: 'features' },
  { id: 'lp-weathers', key: 'weathers' },
  { id: 'lp-why', key: 'why' },
  { id: 'lp-flow', key: 'flow' },
  { id: 'lp-video', key: 'video' },
] as const

// A sticky row of section links under the site's top bar: a click glides to that section
// (a jump with reduced motion), and the section under the middle of the screen is marked.
// The links stay real #anchors, so a Ctrl click or a page without scripts still works.
export function SectionNav() {
  const { t } = useTranslation()
  const [active, setActive] = useState<string | null>(null)

  useEffect(() => {
    if (typeof IntersectionObserver === 'undefined') return
    const inView = new Map<string, boolean>()
    // a thin line across the middle of the screen: the section crossing it is the current one
    const observer = new IntersectionObserver(
      (entries) => {
        for (const entry of entries) inView.set(entry.target.id, entry.isIntersecting)
        setActive(LANDING_SECTIONS.find((s) => inView.get(s.id))?.id ?? null)
      },
      { rootMargin: '-45% 0px -54% 0px' },
    )
    for (const { id } of LANDING_SECTIONS) {
      const section = document.getElementById(id)
      if (section) observer.observe(section)
    }
    return () => observer.disconnect()
  }, [])

  const go = (id: string) => (e: MouseEvent<HTMLAnchorElement>) => {
    if (e.button !== 0 || e.metaKey || e.ctrlKey || e.shiftKey || e.altKey) return
    const section = document.getElementById(id)
    if (!section) return
    e.preventDefault()
    section.scrollIntoView?.({ behavior: prefersMotion() ? 'smooth' : 'auto', block: 'start' })
    setActive(id)
  }

  return (
    <nav className="lp-nav" aria-label={t('landing.nav.label')}>
      <ul>
        {LANDING_SECTIONS.map(({ id, key }) => (
          <li key={id}>
            <a href={`#${id}`} onClick={go(id)} aria-current={active === id ? 'location' : undefined}>
              {t(`landing.nav.${key}`)}
            </a>
          </li>
        ))}
      </ul>
    </nav>
  )
}
