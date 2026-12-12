import { useEffect, useState, type MouseEvent } from 'react'
import { prefersMotion } from '../../../shared/ui/motion/prefersMotion'
import { Results } from './Results'
import { Architecture, Feasibility, Limits, Method, Problem, Roadmap, Summary } from './Sections'
import '../report.css'

const TOC: [string, string, [string, string][]][] = [
  ['summary', 'Tóm tắt', []],
  ['problem', '1. Bài toán', []],
  ['method', '2. Phương pháp', []],
  [
    'arch',
    '3. Kiến trúc',
    [
      ['arch-pipeline', 'Pipeline một ảnh'],
      ['arch-system', 'Hệ thống'],
      ['arch-app', 'Ứng dụng web'],
    ],
  ],
  [
    'results',
    '4. Kết quả',
    [
      ['results-runs', 'Hai lượt benchmark'],
      ['results-ad', 'Chọn D trong A–D'],
      ['results-de', 'Từ D đến E'],
      ['results-cond', 'Theo điều kiện'],
      ['results-night', '5 ảnh đêm có nhãn'],
    ],
  ],
  ['limits', '5. Điểm minh bạch', []],
  ['feasibility', '6. Tính khả thi', []],
  ['roadmap', '7. Hướng phát triển', []],
]
const IDS = TOC.flatMap(([id, , subs]) => [id, ...subs.map(([s]) => s)])

// The technical report at /report (Vietnamese): problem, methods A–E, architecture, the two
// benchmark runs, limits, feasibility, roadmap. The top bar and the foot come from the site (App).
export function ReportPage() {
  const active = useScrollSpy(IDS)

  useEffect(() => {
    const prev = document.title
    document.title = 'WeatherGen · Báo cáo kỹ thuật'
    return () => {
      document.title = prev
    }
  }, [])

  // In-page links scroll without putting #id in the address.
  const jump = (e: MouseEvent<HTMLAnchorElement>, id: string) => {
    e.preventDefault()
    document.getElementById(id)?.scrollIntoView?.({ behavior: prefersMotion() ? 'smooth' : 'auto', block: 'start' })
  }

  return (
    <div className="rp" lang="vi">
      <div className="rp-layout">
        <aside className="rp-toc-wrap">
          <nav aria-label="Mục lục">
            <ul className="rp-toc">
              {TOC.flatMap(([id, label, subs]) => [
                <li key={id}>
                  <a href={`#${id}`} className={active === id ? 'rp-on' : undefined} aria-current={active === id ? 'location' : undefined} onClick={(e) => jump(e, id)}>
                    {label}
                  </a>
                </li>,
                ...subs.map(([sid, sl]) => (
                  <li key={sid}>
                    <a
                      href={`#${sid}`}
                      className={['rp-sub', active === sid && 'rp-on'].filter(Boolean).join(' ')}
                      aria-current={active === sid ? 'location' : undefined}
                      onClick={(e) => jump(e, sid)}
                    >
                      {sl}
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
