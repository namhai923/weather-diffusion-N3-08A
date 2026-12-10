import { prefersMotion } from './prefersMotion'

// The same spring as the real-diffusion switch knob (app/motion.css).
const SPRING = 'linear(0, 0.22 8%, 0.62 18%, 0.92 28%, 1.1 40%, 1.12 46%, 1.06 58%, 0.98 70%, 0.99 80%, 1)'

// Puts a switch's dark pill (.mode-thumb) under a button; false while the switch is hidden.
export function placeThumb(pill: HTMLElement, on: HTMLElement | null): boolean {
  if (!on || !on.offsetWidth) return false
  pill.style.left = `${on.offsetLeft}px`
  pill.style.width = `${on.offsetWidth}px`
  return true
}

// Slides a pill that is already under `to` there from `from`, with a spring.
export function slideThumb(pill: HTMLElement, from: HTMLElement | null, to: HTMLElement | null) {
  if (!from || !to || from === to || !to.offsetWidth || !prefersMotion()) return
  // transform only: the browser runs it off the main thread, so the slide stays smooth while
  // the new page is being drawn (left / width jumped there)
  const dx = from.offsetLeft - to.offsetLeft
  const sx = from.offsetWidth / to.offsetWidth
  pill.animate?.([{ transform: `translateX(${dx}px) scaleX(${sx})` }, { transform: 'none' }], {
    duration: 420,
    easing: SPRING,
  })
  // the words change colour as the pill passes under them (a switch on a page that was hidden
  // would not play a CSS transition)
  const ink = getComputedStyle(from).color
  const white = getComputedStyle(to).color
  to.animate?.([{ color: ink }, { color: white }], { duration: 140, delay: 30, easing: 'ease-out', fill: 'backwards' })
  from.animate?.([{ color: white }, { color: ink }], { duration: 140, easing: 'ease-out' })
}
