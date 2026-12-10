import { useLayoutEffect, useRef } from 'react'
import { placeThumb, slideThumb } from '../../../shared/ui/motion/slideThumb'

export type Show = 'after' | 'before' | 'flick' | 'wipe'

const NAMES: Record<Show, string> = { before: 'Before', after: 'After', flick: 'Flick', wipe: 'Wipe' }
const TITLES: Partial<Record<Show, string>> = {
  flick: 'Flicks between them; or hold Space for the original',
  wipe: 'Drag the line between before and after',
}

// Before / After / Flick / Wipe, with the same sliding pill as Single / Batch.
export function ShowSwitch({ show, onShow }: { show: Show; onShow: (show: Show) => void }) {
  const group = useRef<HTMLDivElement>(null)
  const thumb = useRef<HTMLSpanElement>(null)
  const last = useRef<Show>(show)
  useLayoutEffect(() => {
    const box = group.current
    const pill = thumb.current
    if (!box || !pill) return
    const at = (s: Show) => box.querySelector<HTMLElement>(`button[data-show="${s}"]`)
    const place = () => void placeThumb(pill, at(show))
    place()
    slideThumb(pill, at(last.current), at(show))
    last.current = show
    // its size comes with the page being shown and with the font
    if (typeof ResizeObserver === 'undefined') return
    const sizes = new ResizeObserver(place)
    sizes.observe(box)
    return () => sizes.disconnect()
  }, [show])
  return (
    <div ref={group} className="mode-switch sliding" role="group" aria-label="Show">
      <span ref={thumb} className="mode-thumb" aria-hidden="true" />
      {(['before', 'after', 'flick', 'wipe'] as const).map((s) => (
        <button
          key={s}
          type="button"
          data-show={s}
          aria-pressed={show === s}
          title={TITLES[s]}
          onClick={() => onShow(s)}
        >
          {NAMES[s]}
        </button>
      ))}
    </div>
  )
}
