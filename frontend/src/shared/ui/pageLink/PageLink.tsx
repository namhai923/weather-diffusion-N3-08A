import type { MouseEvent, ReactNode } from 'react'

// A link to another page of this site (landing page, report, app). It is a real link, so a
// middle click or Ctrl opens a new tab; a plain click is handled in the page instead, since the
// site is one single-page app, so the page opens without a reload.
export function PageLink({
  href,
  onGo,
  className,
  current,
  children,
}: {
  href: string
  onGo: () => void
  className?: string
  current?: boolean // the page shown (aria-current)
  children: ReactNode
}) {
  const click = (e: MouseEvent<HTMLAnchorElement>) => {
    if (e.button !== 0 || e.metaKey || e.ctrlKey || e.shiftKey || e.altKey) return
    e.preventDefault()
    onGo()
  }
  return (
    <a className={className} href={href} onClick={click} aria-current={current ? 'page' : undefined}>
      {children}
    </a>
  )
}
