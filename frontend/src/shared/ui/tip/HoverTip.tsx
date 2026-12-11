import { useEffect, useLayoutEffect, useRef, useState, type ReactNode, type RefObject } from 'react'
import { prefersMotion } from '../motion/prefersMotion'
import './HoverTip.css'

// focused by Tab rather than a click (older browsers without :focus-visible count as keyboard)
function keyboardFocus(el: Element) {
  try {
    return el.matches(':focus-visible')
  } catch {
    return true
  }
}

const GAP = 6 // px between the button and its note
const EDGE = 8 // px the note keeps from the window's edges

// Puts the note above its button, centred on it and inside the window; under it only when there
// is no room above.
function place(tip: HTMLElement, button: HTMLElement) {
  const at = button.getBoundingClientRect()
  const middle = at.left + at.width / 2
  const left = Math.max(EDGE, Math.min(middle - tip.offsetWidth / 2, window.innerWidth - EDGE - tip.offsetWidth))
  const above = at.top - GAP - tip.offsetHeight
  const below = above < EDGE
  tip.classList.toggle('below', below)
  tip.style.left = `${left}px`
  tip.style.top = `${below ? at.bottom + GAP : above}px`
  tip.style.setProperty('--tip-x', `${middle - left}px`) // it grows from the button
}

// The note itself. A popover, so it sits over the whole page: no card or column clips it.
function Tip({ id, button, leaving, children }: { id: string; button: RefObject<HTMLElement | null>; leaving: boolean; children: ReactNode }) {
  const tip = useRef<HTMLSpanElement>(null)
  useLayoutEffect(() => {
    const el = tip.current
    if (!el) return
    // a browser without popovers (and jsdom) shows it as a plain fixed box
    if (typeof el.showPopover === 'function') {
      el.popover = 'manual'
      if (!el.matches(':popover-open')) el.showPopover()
    }
    const follow = () => button.current && place(el, button.current)
    follow()
    // the page or a column scrolled (scroll does not bubble: capture it), or the window changed
    window.addEventListener('scroll', follow, true)
    window.addEventListener('resize', follow)
    return () => {
      window.removeEventListener('scroll', follow, true)
      window.removeEventListener('resize', follow)
    }
  }, [button])
  return (
    <span
      ref={tip}
      id={leaving ? undefined : id}
      role={leaving ? undefined : 'tooltip'}
      aria-hidden={leaving || undefined}
      className={`tip${leaving ? ' leaving' : ''}`}
    >
      {children}
    </span>
  )
}

// A small note above its button, shown only while its button is pointed at (or focused from the keyboard);
// a click does not keep it open. It springs out of its button and shrinks back into it: on
// close it stays a moment as `leaving` (hidden from screen readers), then goes.
export function HoverTip({
  id,
  className,
  label,
  children,
}: {
  id: string
  className?: string
  label: ReactNode // the button's content
  children: ReactNode // the popover's content
}) {
  const box = useRef<HTMLSpanElement>(null)
  const button = useRef<HTMLButtonElement>(null)
  const [hover, setHover] = useState(false)
  const [focus, setFocus] = useState(false)
  const open = hover || focus
  const [leaving, setLeaving] = useState(false)
  const [wasOpen, setWasOpen] = useState(open)
  if (open !== wasOpen) {
    setWasOpen(open)
    setLeaving(!open && prefersMotion())
  }
  // a finger cannot point elsewhere: a tap outside closes it
  useEffect(() => {
    if (!open) return
    const onDown = (e: PointerEvent) => {
      if (e.pointerType !== 'touch' || box.current?.contains(e.target as Node)) return
      setHover(false)
      setFocus(false)
    }
    document.addEventListener('pointerdown', onDown)
    return () => document.removeEventListener('pointerdown', onDown)
  }, [open])
  useEffect(() => {
    if (!leaving) return
    const t = setTimeout(() => setLeaving(false), 160)
    return () => clearTimeout(t)
  }, [leaving])
  return (
    <span
      ref={box}
      className={`hover-tip${className ? ` ${className}` : ''}`}
      onMouseEnter={() => setHover(true)}
      onMouseLeave={() => setHover(false)}
    >
      <button
        ref={button}
        type="button"
        className="tip-button"
        aria-expanded={open}
        aria-describedby={open ? id : undefined}
        onFocus={(e) => setFocus(keyboardFocus(e.currentTarget))}
        onBlur={() => setFocus(false)}
        onKeyDown={(e) => {
          if (e.key !== 'Escape') return
          setFocus(false)
          setHover(false)
        }}
      >
        {label}
      </button>
      {(open || leaving) && (
        <Tip id={id} button={button} leaving={!open}>
          {children}
        </Tip>
      )}
    </span>
  )
}

// The ⓘ that opens a HoverTip; `label` names it for screen readers.
export const InfoIcon = ({ label }: { label?: string }) => (
  <svg
    width="16"
    height="16"
    viewBox="0 0 16 16"
    fill="none"
    stroke="currentColor"
    strokeWidth="1.6"
    className="info-icon"
    role={label ? 'img' : undefined}
    aria-label={label}
    aria-hidden={label ? undefined : true}
  >
    <circle className="ring" cx="8" cy="8" r="6.5" />
    <path className="mark" d="M8 7.2v4" strokeLinecap="round" />
    <circle className="mark" cx="8" cy="4.9" r="0.4" fill="currentColor" />
  </svg>
)
