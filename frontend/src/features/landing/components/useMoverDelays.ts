import { useState } from 'react'
import { MOVERS } from './street'

// Each bike's place on its ride, set by one clock for every copy of the picture (the clear one,
// the weather one, the label boxes), so the copies line up wherever the slider cuts them.
export function useMoverDelays() {
  const [delays] = useState(() => Object.fromEntries(MOVERS.map((m) => [m.id, `${-Math.round(performance.now() % (m.seconds * 1000))}ms`])))
  return delays
}
