import { useLayoutEffect, useRef, type ReactNode } from 'react'
import { place, type Mover } from './street'

// One copy of a bike on its ride: the bike, its night light or its label box. Every copy runs
// its ride on the page's own clock, from the clock's zero, so a copy that appears later (the
// lights, when Night is picked) is at exactly the same point of the ride as the others.
// (Working out a delay when the copy renders is not enough: the browser starts the animation
// a little later, by a different amount each time, and near the camera a bike moves far in
// even a tenth of a second.)
export function Ride({ mover, children }: { mover: Mover; children: ReactNode }) {
  const ref = useRef<SVGGElement>(null)
  useLayoutEffect(() => {
    const ride = ref.current?.getAnimations?.().find((a) => !('animationName' in a) || a.animationName === mover.id)
    if (ride) ride.startTime = 0
  }, [mover.id])
  return (
    <g ref={ref} className={mover.id} transform={place(mover.x, mover.rest)}>
      {children}
    </g>
  )
}
