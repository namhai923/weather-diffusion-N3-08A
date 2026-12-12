import { useLayoutEffect, useRef, useState } from 'react'
import type { TipState } from './useChart'

// A tooltip that follows the pointer and stays inside the window (state from useTip).
export function Tip({ tip }: { tip: TipState }) {
  const ref = useRef<HTMLDivElement>(null)
  const [pos, setPos] = useState({ left: 0, top: 0 })
  useLayoutEffect(() => {
    if (!tip || !ref.current) return
    const r = ref.current.getBoundingClientRect()
    let left = tip.x + 14
    let top = tip.y + 14
    if (left + r.width > window.innerWidth - 8) left = tip.x - r.width - 14
    if (top + r.height > window.innerHeight - 8) top = tip.y - r.height - 14
    setPos({ left, top })
  }, [tip])
  if (!tip) return null
  return (
    <div ref={ref} className="rp-tip" style={pos} aria-hidden="true">
      {tip.body}
    </div>
  )
}

// One row of pill buttons, one pressed (a chart's metric switch).
export function Segments<T extends string>({
  label,
  options,
  value,
  onChange,
}: {
  label: string
  options: { id: T; button: string }[]
  value: T
  onChange: (id: T) => void
}) {
  return (
    <div className="rp-ctrl" role="group" aria-label={label}>
      {options.map((o) => (
        <button key={o.id} type="button" className="rp-seg" aria-pressed={o.id === value} onClick={() => onChange(o.id)}>
          {o.button}
        </button>
      ))}
    </div>
  )
}
