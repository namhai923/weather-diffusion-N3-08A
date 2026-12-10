import { useState } from 'react'
import './motion.css'

// A number that bumps (grows and settles) each time it changes, not when it first shows.
export function Bump({ value }: { value: number | string }) {
  const [last, setLast] = useState(value)
  const [changed, setChanged] = useState(false)
  if (value !== last) {
    setLast(value)
    setChanged(true)
  }
  // a new key restarts the animation on every change
  return (
    <span key={String(value)} className={changed ? 'bump' : undefined}>
      {value}
    </span>
  )
}
