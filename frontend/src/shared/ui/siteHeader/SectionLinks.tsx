import { useEffect, useRef, useState, type MouseEvent } from 'react'
import { useTranslation } from 'react-i18next'
import { prefersMotion } from '../motion/prefersMotion'

// A section of the page shown: the element id and the i18n key of its link text.
export type PageSection = { id: string; label: string }

// The top bar's links to the sections of a long page. A click glides to the section (a jump
// with reduced motion); the section crossing the middle of the screen is marked. While a click's
// glide is under way the clicked link stays marked, rather than the mark running through every
// section passed on the way. The page may
// render after the top bar (it is loaded lazily), so the sections are looked for until all are
// there. The links stay real #anchors, so a Ctrl click or a page without scripts still works.
export function SectionLinks({ sections }: { sections: readonly PageSection[] }) {
  const { t } = useTranslation()
  const [active, setActive] = useState<string | null>(null)
  const list = useRef<HTMLUListElement>(null)
  // set while a click's glide is under way: the scroll spy waits until the page is still again
  const gliding = useRef<(() => void) | null>(null)

  useEffect(() => {
    if (typeof IntersectionObserver === 'undefined') return
    const inView = new Map<string, boolean>()
    const watched = new Set<string>()
    const mark = () => setActive(sections.find((s) => inView.get(s.id))?.id ?? null)
    // a thin line across the middle of the screen: the section crossing it is the current one
    const spy = new IntersectionObserver(
      (entries) => {
        for (const entry of entries) inView.set(entry.target.id, entry.isIntersecting)
        if (!gliding.current) mark()
      },
      { rootMargin: '-45% 0px -54% 0px' },
    )
    const watch = () => {
      for (const { id } of sections) {
        const el = watched.has(id) ? null : document.getElementById(id)
        if (el) {
          spy.observe(el)
          watched.add(id)
        }
      }
      return watched.size === sections.length
    }
    let later: MutationObserver | undefined
    if (!watch()) {
      later = new MutationObserver(() => {
        if (watch()) later?.disconnect()
      })
      later.observe(document.body, { childList: true, subtree: true })
    }
    return () => {
      later?.disconnect()
      spy.disconnect()
      gliding.current?.()
    }
  }, [sections])

  // on a phone the row scrolls sideways: bring the marked link into it (the row only, not the page)
  useEffect(() => {
    const row = list.current
    const link = active ? row?.querySelector<HTMLElement>(`a[href="#${active}"]`) : null
    if (!row || !link || row.scrollWidth <= row.clientWidth) return
    const left = link.offsetLeft - (row.clientWidth - link.offsetWidth) / 2
    row.scrollTo?.({ left, behavior: prefersMotion() ? 'smooth' : 'auto' })
  }, [active])

  const go = (id: string) => (e: MouseEvent<HTMLAnchorElement>) => {
    if (e.button !== 0 || e.metaKey || e.ctrlKey || e.shiftKey || e.altKey) return
    const section = document.getElementById(id)
    if (!section) return
    e.preventDefault()
    setActive(id)
    holdMark()
    section.scrollIntoView?.({ behavior: prefersMotion() ? 'smooth' : 'auto', block: 'start' })
  }

  // keep the clicked link marked until the page has stopped scrolling (no scroll for 150 ms, or
  // 3 s at most); the scroll spy takes over again at the reader's next scroll
  const holdMark = () => {
    gliding.current?.()
    let quiet = 0
    const stop = () => {
      window.clearTimeout(quiet)
      window.clearTimeout(cap)
      window.removeEventListener('scroll', wait)
      gliding.current = null
    }
    const wait = () => {
      window.clearTimeout(quiet)
      quiet = window.setTimeout(stop, 150)
    }
    const cap = window.setTimeout(stop, 3000)
    window.addEventListener('scroll', wait, { passive: true })
    wait()
    gliding.current = stop
  }

  return (
    <nav className="site-sections" aria-label={t('site.sections')}>
      <ul ref={list}>
        {sections.map(({ id, label }) => (
          <li key={id}>
            <a href={`#${id}`} onClick={go(id)} aria-current={active === id ? 'location' : undefined}>
              {t(label)}
            </a>
          </li>
        ))}
      </ul>
    </nav>
  )
}
