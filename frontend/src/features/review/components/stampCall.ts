import { prefersMotion } from '../../../shared/ui/motion/prefersMotion'
import type { HumanDecision } from '../model/review'

// stamped on the picture when a call is made
const STAMP: Record<HumanDecision, string> = {
  keep: 'Kept',
  fixed: 'Kept, fixed',
  dump: 'Dumped',
}

// The decided picture gets its stamp and fades into the next one. A copy does it, over the
// next picture which is already there, so a fast reviewer never waits for it. After the
// `last` call there is no next one: the copy stays, and goes with the card as that fades.
export function stampCall(decision: HumanDecision, last: boolean) {
  if (!prefersMotion()) return
  const canvas = document.querySelector('.review-stage .editor-canvas')
  const layer = canvas?.querySelector<HTMLElement>('.editor-zoom')
  const picture = layer?.querySelector<HTMLImageElement>(':scope > img')
  if (!canvas || !layer || !picture?.naturalWidth) return
  canvas.querySelector('.call-copy')?.remove() // the last call's, when the next one comes fast

  const copy = document.createElement('div')
  copy.className = 'call-copy'
  copy.setAttribute('aria-hidden', 'true')
  const img = document.createElement('img')
  img.src = picture.src
  img.decoding = 'sync'
  img.alt = ''
  img.style.transform = layer.style.transform // at the zoom it had
  const stamp = document.createElement('span')
  stamp.className = `review-stamp ${decision}`
  stamp.textContent = STAMP[decision]
  copy.append(img, stamp)
  layer.after(copy)

  stamp.animate(
    [
      {
        opacity: 0,
        transform: 'translate(-50%, -50%) rotate(-16deg) scale(1.5)',
      },
      {},
    ],
    { duration: 260, easing: 'cubic-bezier(0.34, 1.56, 0.64, 1)' },
  )
  if (last) {
    setTimeout(() => copy.remove(), 1500) // in case the person opened another picture meanwhile
    copy.style.background = getComputedStyle(canvas).backgroundColor
    return
  }
  // the picture goes first, its stamp a little after
  const ground = getComputedStyle(canvas).backgroundColor
  const away = {
    duration: 300,
    delay: 280,
    easing: 'ease-out',
    fill: 'forwards',
  } as const
  img.animate([{ opacity: 1 }, { opacity: 0 }], away)
  copy.animate([{ backgroundColor: ground }, { backgroundColor: 'transparent' }], { ...away, fill: 'both' })
  const fade = copy.animate([{ opacity: 1 }, { opacity: 1, offset: 0.7 }, { opacity: 0 }], { duration: 750 })
  fade.onfinish = fade.oncancel = () => copy.remove()
}
