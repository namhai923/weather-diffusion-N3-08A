import type { ReactNode } from 'react'
import { Mascot } from '../mascot/Mascot'
import './DropHint.css'

// Shown over a card that has no drop zone left (a photo already shown) while files are dragged
// onto it: a marching dashed edge and the mascot, bouncing and grinning, saying what may be dropped.
export function DropHint({ children }: { children: ReactNode }) {
  return (
    <div className="drop-hint" aria-hidden="true">
      <svg className="drop-ants">
        <rect x="2" y="2" rx="16" />
      </svg>
      <Mascot size={64} grin />
      <span>{children}</span>
    </div>
  )
}
