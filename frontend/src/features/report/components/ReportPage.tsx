import { useEffect, useState, type MouseEvent } from 'react'
import { useTranslation } from 'react-i18next'
import { prefersMotion } from '../../../shared/ui/motion/prefersMotion'
import { Results } from './Results'
import { Architecture, Feasibility, Limits, Method, Problem, Roadmap, Summary } from './Sections'
import '../report.css'

// Section ids, each with its subsections. The link texts are under report.toc.<id>.
const TOC: [string, string[]][] = [
  ['summary', []],
  ['problem', []],
  ['method', []],
  ['arch', ['arch-pipeline', 'arch-system', 'arch-app']],
  ['results', ['results-runs', 'results-ad', 'results-de', 'results-cond', 'results-night']],
  ['limits', []],
  ['feasibility', []],
  ['roadmap', []],
]
const IDS = TOC.flatMap(([id, subs]) => [id, ...subs])

// The technical report at /report (English or Vietnamese): problem, methods A–E, architecture, the two
// benchmark runs, limits, feasibility, roadmap. The top bar and the foot come from the site (App).
export function ReportPage() {
  const { t, i18n } = useTranslation()
  const active = useScrollSpy(IDS)
  const title = t('report.title')

  useEffect(() => {
    const prev = document.title
    document.title = title
    return () => {
      document.title = prev
    }
  }, [title])

  // In-page links scroll without putting #id in the address.
  const jump = (e: MouseEvent<HTMLAnchorElement>, id: string) => {
    e.preventDefault()
    document.getElementById(id)?.scrollIntoView?.({ behavior: prefersMotion() ? 'smooth' : 'auto', block: 'start' })
  }

  return (
    <div className="rp" lang={i18n.language}>
      <div className="rp-layout">
        <aside className="rp-toc-wrap">
          <nav aria-label={t('report.toc.label')}>
            <ul className="rp-toc">
              {TOC.flatMap(([id, subs]) => [
                <li key={id}>
                  <a href={`#${id}`} className={active === id ? 'rp-on' : undefined} aria-current={active === id ? 'location' : undefined} onClick={(e) => jump(e, id)}>
                    {t(`report.toc.${id}`)}
                  </a>
                </li>,
                ...subs.map((sid) => (
                  <li key={sid}>
                    <a
                      href={`#${sid}`}
                      className={['rp-sub', active === sid && 'rp-on'].filter(Boolean).join(' ')}
                      aria-current={active === sid ? 'location' : undefined}
                      onClick={(e) => jump(e, sid)}
                    >
                      {t(`report.toc.${sid}`)}
                    </a>
                  </li>
                )),
              ])}
            </ul>
          </nav>
        </aside>
        <main>
          <Summary />
          <Problem />
          <Method />
          <Architecture />
          <Results />
          <Limits />
          <Feasibility />
          <Roadmap />
        </main>
      </div>
    </div>
  )
}

// The section (or subsection) being read: the last one whose top passed 15% of the window.
function useScrollSpy(ids: string[]) {
  const [active, setActive] = useState(ids[0])
  useEffect(() => {
    if (typeof IntersectionObserver !== 'function') return
    const io = new IntersectionObserver(
      (entries) => {
        for (const e of entries) if (e.isIntersecting) setActive(e.target.id)
      },
      { rootMargin: '-15% 0px -75% 0px' },
    )
    for (const id of ids) {
      const el = document.getElementById(id)
      if (el) io.observe(el)
    }
    return () => io.disconnect()
  }, [ids])
  return active
}
