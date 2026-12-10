import { act, render } from '@testing-library/react'
import { useRef } from 'react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { setReducedMotion } from '../shared/ui/motion/testMotion'
import { usePageSlide } from './pageSlide'
import type { View } from './routes'

function Shell({ view }: { view: View }) {
  const shell = useRef<HTMLDivElement>(null)
  usePageSlide(shell, view)
  return (
    <div className="shell" ref={shell}>
      {(['single', 'batch', 'review'] as const).map((v) => (
        <div key={v} className="view" data-view={v} hidden={view !== v}>
          <main className="main">
            <header className="topbar">{v}</header>
            <section className="card">{v} card</section>
          </main>
          <aside className="settings">{v} settings</aside>
        </div>
      ))}
    </div>
  )
}

const animated: { el: Element; frames: Keyframe[] }[] = []

describe('usePageSlide', () => {
  beforeEach(() => {
    vi.useFakeTimers()
    animated.length = 0
    Element.prototype.animate = function (this: Element, frames: Keyframe[] | PropertyIndexedKeyframes | null) {
      animated.push({ el: this, frames: frames as Keyframe[] })
      return { cancel() {} } as Animation
    }
  })
  afterEach(() => {
    vi.useRealTimers()
    setReducedMotion(null)
    Reflect.deleteProperty(Element.prototype, 'animate')
  })

  it('slides the new page in from the menu direction and keeps the old one a moment', () => {
    setReducedMotion(false)
    const { container, rerender } = render(<Shell view="single" />)
    rerender(<Shell view="batch" />)
    const single = container.querySelector<HTMLElement>('[data-view=single]')!
    // the old page stays on screen, its main column laid over the new one; its settings go
    expect(single).toHaveClass('leaving')
    expect(single.querySelector('.main')).toHaveClass('leaving-col')
    expect(single.querySelector('.settings')).not.toHaveClass('leaving-col')
    // going down the menu: the new cards come from the right, the top bar does not move
    const incoming = animated.filter((a) => a.el.closest('[data-view=batch]'))
    expect(incoming.map((a) => a.el.className)).toEqual(['card'])
    expect(incoming[0].frames[0].transform).toBe('translateX(28px)')
    act(() => void vi.advanceTimersByTime(300))
    expect(single).not.toHaveClass('leaving')
    expect(single.hidden).toBe(true)

    // to review the settings column moves too, and back up the menu it comes from the left
    animated.length = 0
    rerender(<Shell view="review" />)
    expect(animated.filter((a) => a.el.closest('[data-view=review]')).map((a) => a.el.className)).toEqual(['card', 'settings'])
    animated.length = 0
    rerender(<Shell view="single" />)
    expect(animated.find((a) => a.el.closest('[data-view=single]'))!.frames[0].transform).toBe('translateX(-28px)')
  })

  it('changes the page at once with reduced motion', () => {
    setReducedMotion(true)
    const { container, rerender } = render(<Shell view="single" />)
    rerender(<Shell view="batch" />)
    expect(container.querySelector('.leaving')).toBeNull()
    expect(animated).toEqual([])
  })
})
