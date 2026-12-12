import { prefersMotion } from './prefersMotion'

// Buttons that answer a press with a ripple from the pointer (styled in app/motion.css).
const SELECTOR = '.primary, .secondary, .chip, .change-photo, .site-cell'

// One listener for the whole page; returns its remover. The ripple sits in its own layer, clipped
// to the button's shape, so the button itself need not clip (a chip's ring bursts outside it);
// both are removed once the ripple has played. The button must be positioned.
export function installRipple(root: Document = document): () => void {
  const onDown = (e: PointerEvent) => {
    if (e.button !== 0 || !prefersMotion()) return
    const el = (e.target as Element | null)?.closest?.(SELECTOR) as HTMLElement | null
    if (!el || el.matches(':disabled') || el.querySelector(':scope > input:disabled')) return
    const r = el.getBoundingClientRect()
    const x = e.clientX - r.left
    const y = e.clientY - r.top
    // just big enough to reach the farthest corner, so the wave is seen spreading from the
    // pointer the whole way, not filling the button at once
    const d = 2 * Math.hypot(Math.max(x, r.width - x), Math.max(y, r.height - y))
    const layer = document.createElement('span')
    layer.className = 'ripple-layer'
    layer.setAttribute('aria-hidden', 'true')
    const s = document.createElement('span')
    s.className = 'ripple'
    s.style.cssText = `width:${d}px;height:${d}px;left:${x - d / 2}px;top:${y - d / 2}px`
    layer.appendChild(s)
    el.appendChild(layer)
    const drop = () => layer.remove()
    s.addEventListener('animationend', drop)
    setTimeout(drop, 900)
  }
  root.addEventListener('pointerdown', onDown)
  return () => root.removeEventListener('pointerdown', onDown)
}
