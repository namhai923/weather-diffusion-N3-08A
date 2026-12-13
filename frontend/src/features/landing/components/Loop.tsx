import { useEffect, useLayoutEffect, useRef, useState } from 'react'
import { useTranslation } from 'react-i18next'
import { INK } from './drawing'
import { StickCloud } from './StickCloud'

// "The WeatherGen way": a yellow track with the four steps on its lane. An orange dot runs round
// the lane, each step lights up as the dot reaches it, and the walking mascot in the middle
// watches the dot. Reduced motion: the dot rests on the first step.

const STEPS = ['way', 'pick', 'check', 'keep'] // under landing.loop.steps
const LAP_MS = 9000

// The track for the width it has. Wide: a flat stadium with two steps on each straight. Narrow
// (a phone): two steps did not fit on a straight, so the stadium stands upright and each step
// sits on one side, clockwise from the top; the track leaves room beside it for the side steps.
type Track = { w: number; h: number; lane: number; upright: boolean }
function trackSize(width: number): Track {
  if (width >= 640) return { w: Math.min(1060, width), h: 300, lane: 28, upright: false }
  return { w: Math.max(150, Math.min(240, width - 150)), h: 400, lane: 16, upright: true }
}

// the lane (the inner line), clockwise from the top left (flat) or the top (upright)
function lanePath({ w: W, h: H, lane: L, upright }: Track) {
  if (!upright) {
    const R = H / 2
    return `M${R} ${L}H${W - R}A${R - L} ${R - L} 0 0 1 ${W - R} ${H - L}H${R}A${R - L} ${R - L} 0 0 1 ${R} ${L}z`
  }
  const R = W / 2
  const r = R - L
  return `M${R} ${L}A${r} ${r} 0 0 1 ${W - L} ${R}V${H - R}A${r} ${r} 0 0 1 ${R} ${H - L}A${r} ${r} 0 0 1 ${L} ${H - R}V${R}A${r} ${r} 0 0 1 ${R} ${L}z`
}

// where each step sits
function stepPoints({ w: W, h: H, lane: L, upright }: Track): [number, number][] {
  if (upright)
    return [
      // the side steps sit above and below the mascot in the middle
      [W / 2, L],
      [W - L, H * 0.3],
      [W / 2, H - L],
      [L, H * 0.7],
    ]
  return [
    [0.22 * W, L],
    [0.74 * W, L],
    [0.74 * W, H - L],
    [0.22 * W, H - L],
  ]
}

export function Loop({ motion }: { motion: boolean }) {
  const { t } = useTranslation()
  const wrapRef = useRef<HTMLDivElement>(null)
  const pathRef = useRef<SVGPathElement>(null)
  const dotRef = useRef<HTMLDivElement>(null)
  const [size, setSize] = useState(() => trackSize(1060))
  const [lit, setLit] = useState(0)
  const [eyes, setEyes] = useState({ x: 0, y: 0 })

  useLayoutEffect(() => {
    const el = wrapRef.current
    if (!el) return
    const fit = () => setSize((s) => {
      const n = trackSize(el.clientWidth)
      return n.w === s.w && n.h === s.h && n.upright === s.upright ? s : n
    })
    fit()
    if (typeof ResizeObserver === 'undefined') return
    const ro = new ResizeObserver(fit)
    ro.observe(el)
    return () => ro.disconnect()
  }, [])

  const { w: W, h: H, upright } = size
  const R = upright ? W / 2 : H / 2
  const d = lanePath(size)
  const points = stepPoints(size)

  useEffect(() => {
    const path = pathRef.current
    const dot = dotRef.current
    if (!path || !dot || typeof path.getTotalLength !== 'function') return
    const len = path.getTotalLength()
    // where each step sits along the lane
    const at = stepPoints(size).map(([x, y]) => {
      let best = 0
      let dist = Infinity
      for (let t = 0; t < len; t += 4) {
        const p = path.getPointAtLength(t)
        const e = (p.x - x) ** 2 + (p.y - y) ** 2
        if (e < dist) {
          dist = e
          best = t
        }
      }
      return best
    })
    let frame = 0
    let shown = -2
    const place = (t: number) => {
      const p = path.getPointAtLength(t)
      dot.style.transform = `translate(${p.x}px, ${p.y}px)`
      // a step lights a little before the dot reaches it and stays lit until it has passed
      const now = at.findIndex((a) => {
        const g = (t - a + len) % len
        return g < len * 0.08 || g > len * 0.975
      })
      if (now !== shown) {
        shown = now
        setLit(now)
      }
      setEyes({ x: (p.x / size.w - 0.5) * 3, y: (p.y / size.h - 0.5) * 2 })
    }
    if (!motion) {
      place(at[0])
      return
    }
    const tick = (ms: number) => {
      place(((ms / LAP_MS) * len) % len)
      frame = requestAnimationFrame(tick)
    }
    frame = requestAnimationFrame(tick)
    return () => cancelAnimationFrame(frame)
  }, [size, motion])

  const scale = upright ? Math.min(1.6, (W - 40) / 64) : 2.9
  return (
    <section className="lp-loop" id="lp-flow" aria-labelledby="lp-loop-title">
      <h2 id="lp-loop-title">{t('landing.loop.title')}</h2>
      <div className="lp-track-wrap" ref={wrapRef}>
        <div className="lp-track" style={{ width: W, height: H }}>
          <svg className="lp-lane" viewBox={`0 0 ${W} ${H}`} width={W} height={H} aria-hidden="true">
            <rect x={0.75} y={0.75} width={W - 1.5} height={H - 1.5} rx={R} fill="#FFD565" stroke={INK} strokeWidth={1.5} />
            <path ref={pathRef} d={d} fill="none" stroke={INK} strokeWidth={1.5} />
          </svg>
          <ol className="lp-steps">
            {STEPS.map((step, i) => (
              <li key={step} className={`lp-step${lit === i ? ' lit' : ''}`} style={{ left: points[i][0], top: points[i][1] }}>
                {t(`landing.loop.steps.${step}`)}
              </li>
            ))}
          </ol>
          <div className="lp-dot" ref={dotRef} aria-hidden="true" />
          <svg className="lp-walker" viewBox="0 10 64 52" width={64 * scale} aria-hidden="true">
            <StickCloud
              s={1}
              mouth="grin"
              bob={1.2}
              armL={[25, '25;-15;25', 0.9]}
              armR={[-25, '-25;15;-25', 0.9]}
              legL={[10, '10;-12;10', 0.9]}
              legR={[-10, '-10;12;-10', 0.9]}
              eyes={eyes}
              motion={motion}
            />
          </svg>
        </div>
      </div>
    </section>
  )
}
