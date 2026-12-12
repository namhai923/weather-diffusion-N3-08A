import { useState, type ReactNode } from 'react'
import { place, type Mover } from './street'

// One copy of a bike on its ride: the bike, its night light or its label box. Each copy sets
// its start by one clock (the page's) when it appears, so copies that appear later, like the
// lights when night is picked, still ride exactly with the others.
export function Ride({ mover, children }: { mover: Mover; children: ReactNode }) {
  const [delay] = useState(() => `${-Math.round(performance.now() % (mover.seconds * 1000))}ms`)
  return (
    <g className={mover.id} transform={place(mover.x, mover.rest)} style={{ animationDelay: delay }}>
      {children}
    </g>
  )
}
