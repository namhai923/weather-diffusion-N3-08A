import { useEffect, useRef, useState } from 'react'
import { prefersMotion } from './prefersMotion'

// Counts up to `target` over `ms` whenever the target changes: from 0 (the label check's score),
// or with from = 'last' from the number shown so far (the diffusion steps, which grow between
// polls). Without motion (or in tests) it is the target at once.
export function useCountUp(target: number, ms = 700, from: 'zero' | 'last' = 'zero'): number {
  const [shown, setShown] = useState(() => (prefersMotion() ? 0 : target))
  const last = useRef(shown)
  useEffect(() => {
    const animate = prefersMotion()
    const start = from === 'last' ? last.current : 0
    let frame = 0
    const t0 = performance.now()
    // performance.now(), not the frame's own time: that can be earlier than t0
    const tick = () => {
      const k = animate ? Math.min(1, Math.max(0, (performance.now() - t0) / ms)) : 1
      const n = Math.round(start + (target - start) * (1 - (1 - k) ** 3))
      last.current = n
      setShown(n)
      if (k < 1) frame = requestAnimationFrame(tick)
    }
    frame = requestAnimationFrame(tick)
    return () => cancelAnimationFrame(frame)
  }, [target, ms, from])
  return shown
}
