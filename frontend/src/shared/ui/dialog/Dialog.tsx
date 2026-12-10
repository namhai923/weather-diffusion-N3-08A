import { useEffect, useRef, useState, type ReactNode } from 'react'
import './Dialog.css'

// A modal dialog over a dimmed backdrop. On open it focuses the element marked data-autofocus
// (else the dialog); Escape or a click on the backdrop closes it; on close the focus goes back
// to where it was. The box is rounded and clipped and its body scrolls inside it, so the
// scrollbar is cut by the rounded corners (a box's own scrollbar runs past its border-radius).
// `head` stays in place over the scrolling body, with a shadow once something is under it.
// className goes on the box (e.g. "card"); style the content through `.dialog-body`.
export function Dialog({
  label,
  className,
  head,
  onClose,
  children,
}: {
  label: string
  className?: string
  head?: ReactNode
  onClose: () => void
  children: ReactNode
}) {
  const box = useRef<HTMLDivElement>(null)
  const close = useRef(onClose)
  const [scrolled, setScrolled] = useState(false)
  useEffect(() => {
    close.current = onClose
  }, [onClose])

  useEffect(() => {
    const opener = document.activeElement instanceof HTMLElement ? document.activeElement : null
    const first = box.current?.querySelector<HTMLElement>('[data-autofocus]') ?? box.current
    first?.focus()
    const onKey = (e: KeyboardEvent) => e.key === 'Escape' && close.current()
    window.addEventListener('keydown', onKey)
    return () => {
      window.removeEventListener('keydown', onKey)
      opener?.focus()
    }
  }, [])

  return (
    <div className="overlay-backdrop" onClick={onClose}>
      <div
        ref={box}
        className={`dialog${className ? ` ${className}` : ''}`}
        role="dialog"
        aria-modal="true"
        aria-label={label}
        tabIndex={-1}
        onClick={(e) => e.stopPropagation()}
      >
        {head && <div className={`dialog-head${scrolled ? ' scrolled' : ''}`}>{head}</div>}
        <div className="dialog-body" onScroll={(e) => setScrolled(e.currentTarget.scrollTop > 2)}>
          {children}
        </div>
      </div>
    </div>
  )
}
