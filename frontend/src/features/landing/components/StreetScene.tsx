import { memo, useId } from 'react'
import { INK } from './drawing'
import { useMoverDelays } from './useMoverDelays'
import { at, MOVERS, place, points, pxPerMetre, SPOTS, type Pt, type SceneWeather } from './street'

// Hanoi's train street, drawn (no real photo: BDD100K images are not ours to publish), in one
// weather: tube houses close on both sides, coffee stools by the rails, wires overhead and a
// train waiting at the end, while two motorbikes ride through. The shapes are the same in
// every weather, only the light and the weather on top change, which is the point the hero
// makes. Its labeled objects are LABEL_BOXES and MOVERS (street.ts).

// The outline. Things drawn in metres take `u`, the metres one px of line takes where they
// stand; the bikes come close, so their lines stay the same in px instead (landing.css).
const o = {
  stroke: INK,
  strokeLinejoin: 'round',
  strokeLinecap: 'round',
} as const
// a line that thins with distance
const lineAt = (z: number) => Math.max(0.7, Math.min(2.5, 24 / z))

const SKY: Record<SceneWeather, string> = {
  clear: '#9CCBF0',
  rain: '#8592a8',
  fog: '#c9d1da',
  snow: '#cfd8e2',
  night: '#2b3566',
}
const TINT: Partial<Record<SceneWeather, [string, number]>> = {
  rain: ['#24324f', 0.32],
  snow: ['#e9eef5', 0.12],
  night: ['#0b1030', 0.6],
}
// the same tint as a filter, for what stands in front of the lit windows: mixes each colour
// with the tint's, by its opacity
function tintMatrix([hex, a]: [string, number]) {
  const [r, g, b] = [1, 3, 5].map((i) => parseInt(hex.slice(i, i + 2), 16) / 255)
  const k = 1 - a
  return `${k} 0 0 0 ${r * a} 0 ${k} 0 0 ${g * a} 0 0 ${k} 0 ${b * a} 0 0 0 1 0`
}
// concrete, ballast, sleepers: wet in the rain, white in the snow
const GROUND: Record<'dry' | 'rain' | 'snow', [string, string, string]> = {
  dry: ['#cfc6b6', '#a59d92', '#8a6a4f'],
  rain: ['#a29b8f', '#827b72', '#6c533f'],
  snow: ['#f2f5f9', '#e2e7ee', '#c9ced6'],
}

// ---- the houses: narrow tube houses, the house fronts 3.4 m each side of the track ----
const FRONT = 3.4
const PAINT = ['#e9b949', '#9dc3c9', '#e8a7a0', '#efe2c2', '#a8d5ba', '#d99a5b', '#c7bfe3', '#f2d27c', '#b9d3e8']
const SHADE = ['#c99a2f', '#7ea5ab', '#c9867f', '#cfc1a0', '#86b598', '#b97c40', '#a69ec4', '#d2b25c', '#97b2c8']
const SHUTTER = ['#3f7d5a', '#2f6f8f', '#8a5a35', '#4f8a4b', '#6d5a9e']
const AWNING = ['#d9534f', '#3f8f5a', '#2f6f8f', '#e08a2e', '#8a5a9e']
const TALL = [9.6, 7.8, 11.4, 8.8, 10.6, 7.4, 9.2, 12.2, 8.4, 10.8, 7.9, 9.9, 11, 8.6, 10.2, 9, 11.6, 8.2]
// where each house starts and ends along the street, nearest first
const ROWS: { side: -1 | 1; edges: number[]; shift: number }[] = [
  {
    side: -1,
    edges: [1.2, 4.6, 8.4, 12, 15.4, 18.8, 22.6, 26.2, 30, 34, 38.5, 43, 48, 54, 61, 70, 82, 98, 125],
    shift: 0,
  },
  {
    side: 1,
    edges: [1.2, 3.9, 7.7, 11.3, 14.9, 18.4, 22, 25.8, 29.4, 33.4, 37.6, 42.4, 47.4, 53, 60, 69, 80, 96, 125],
    shift: 4,
  },
]

// a rectangle on a house front (x fixed): from z0 to z1 along the street, y0 to y1 up
const onFront = (x: number, z0: number, z1: number, y0: number, y1: number) => points([at(x, y0, z0), at(x, y0, z1), at(x, y1, z1), at(x, y1, z0)])
// a rectangle on the ground: x0 to x1 across, z0 to z1 ahead
const onGround = (x0: number, x1: number, z0: number, z1: number, y = 0) => points([at(x0, y, z0), at(x1, y, z0), at(x1, y, z1), at(x0, y, z1)])

type Poly = { pts: string; fill: string; w: number }
type House = {
  key: string
  z: number
  side: Poly | null // the bare side a taller house shows above its nearer neighbour
  wall: Poly
  cap: Poly
  shop: Poly | null
  roll: Poly | null // the rolled-up metal shutter over the shop
  awning: Poly | null
  windows: (Poly & { lit: boolean })[]
  shutters: Poly[]
  balconies: { floor: Poly; rail: Poly; bars: string; plant: Pt; r: number }[]
  snowCap: Poly
  snowAwning: Poly | null
}

function houses(): House[] {
  const out: House[] = []
  for (const { side, edges, shift } of ROWS) {
    const x = side * FRONT
    for (let i = 0; i < edges.length - 1; i++) {
      const z0 = edges[i]
      const z1 = edges[i + 1]
      const n = i + shift
      const h = TALL[n % TALL.length]
      const nearer = i > 0 ? TALL[(n - 1) % TALL.length] : h
      const w = lineAt(z0)
      const deep = z1 - z0
      const near = z1 < 40
      const house: House = {
        key: `${side}:${z0}`,
        z: z0,
        side:
          h > nearer
            ? {
                pts: points([at(x, nearer, z0), at(x, h, z0), at(side * 10, h, z0), at(side * 10, nearer, z0)]),
                fill: SHADE[(n * 3) % SHADE.length],
                w,
              }
            : null,
        wall: {
          pts: onFront(x, z0, z1, 0, h),
          fill: PAINT[(n * 3) % PAINT.length],
          w,
        },
        cap: {
          pts: onFront(x, z0, z1, h - 0.4, h),
          fill: SHADE[(n * 3) % SHADE.length],
          w,
        },
        shop:
          z0 < 70
            ? {
                pts: onFront(x, z0 + 0.35, z1 - 0.35, 0, 2.4),
                fill: '#5a4538',
                w,
              }
            : null,
        roll:
          z0 < 40
            ? {
                pts: onFront(x, z0 + 0.35, z1 - 0.35, 2.05, 2.4),
                fill: '#a3a8ad',
                w,
              }
            : null,
        awning:
          z0 < 60
            ? {
                pts: points([at(x, 2.9, z0 + 0.25), at(x, 2.9, z1 - 0.25), at(side * 2.6, 2.45, z1 - 0.25), at(side * 2.6, 2.45, z0 + 0.25)]),
                fill: AWNING[n % AWNING.length],
                w,
              }
            : null,
        windows: [],
        shutters: [],
        balconies: [],
        snowCap: {
          pts: onFront(x, z0 - 0.05, z1 + 0.05, h - 0.05, h + 0.28),
          fill: '#fff',
          w,
        },
        snowAwning:
          z0 < 60
            ? {
                pts: points([at(x, 2.98, z0 + 0.25), at(x, 2.98, z1 - 0.25), at(side * 2.6, 2.53, z1 - 0.25), at(side * 2.6, 2.53, z0 + 0.25)]),
                fill: '#fff',
                w,
              }
            : null,
      }
      const pad = deep > 3 ? 0.65 : 0.45
      for (let k = 1; k * 3.2 + 2.6 < h - 0.4; k++) {
        const y = k * 3.2
        house.windows.push({
          pts: onFront(x, z0 + pad, z1 - pad, y + 0.8, y + 2.4),
          fill: '#dcebf5',
          w,
          lit: (n * 7 + k * 3) % 3 !== 0,
        })
        if (!near) continue
        const shutter = SHUTTER[(n + k) % SHUTTER.length]
        house.shutters.push(
          {
            pts: onFront(x, z0 + pad - 0.34, z0 + pad - 0.03, y + 0.8, y + 2.4),
            fill: shutter,
            w,
          },
          {
            pts: onFront(x, z1 - pad + 0.03, z1 - pad + 0.34, y + 0.8, y + 2.4),
            fill: shutter,
            w,
          },
        )
        if ((n + k) % 2 === 0 && z1 < 32) {
          const out = side * (FRONT - 0.6)
          const b0 = z0 + 0.2
          const b1 = z1 - 0.2
          const bars = Array.from({ length: 6 }, (_, j) => {
            const zb = b0 + ((b1 - b0) * (j + 0.5)) / 6
            const [ax, ay] = at(out, y, zb)
            const [bx, by] = at(out, y + 1, zb)
            return `M${ax.toFixed(1)} ${ay.toFixed(1)}L${bx.toFixed(1)} ${by.toFixed(1)}`
          }).join('')
          house.balconies.push({
            floor: {
              pts: points([at(x, y, b0), at(x, y, b1), at(out, y, b1), at(out, y, b0)]),
              fill: '#d8d2c8',
              w,
            },
            rail: {
              pts: onFront(out, b0, b1, y + 0.92, y + 1.02),
              fill: shutter,
              w,
            },
            bars,
            plant: at(out + side * 0.1, y + 1.25, (b0 + b1) / 2),
            r: 0.3 * pxPerMetre((b0 + b1) / 2),
          })
        }
      }
      out.push(house)
    }
  }
  // far to near, so a nearer house covers a farther one
  return out.sort((a, b) => b.z - a.z)
}
const HOUSES = houses()

// ---- the ground: concrete, the ballast, the sleepers and the two rails (metre gauge) ----
const SLEEPERS = Array.from({ length: 110 }, (_, i) => 1.1 + i * 0.62).map((z) => ({
  z,
  pts: onGround(-0.85, 0.85, z, z + 0.22),
  w: lineAt(z) * 0.8,
}))
const RAILS = [-0.5, 0.5].map((x) => ({
  x,
  pts: points([at(x - 0.04, 0.12, 1), at(x - 0.04, 0.12, 400), at(x + 0.04, 0.12, 400), at(x + 0.04, 0.12, 1)]),
}))
const RAIL_SHINE = [-0.5, 0.5].map((x) => {
  const [ax, ay] = at(x, 0.13, 1)
  const [bx, by] = at(x, 0.13, 400)
  return `M${ax.toFixed(1)} ${ay.toFixed(1)}L${bx.toFixed(1)} ${by.toFixed(1)}`
})
// puddles in the rain: circles on the ground look squashed
const PUDDLES = [
  { x: -2, z: 3.4, r: 0.55 },
  { x: 1.9, z: 4.6, r: 0.5 },
  { x: -1.6, z: 9, r: 0.6 },
  { x: 2.2, z: 13, r: 0.7 },
  { x: 0, z: 6.2, r: 0.35 },
].map(({ x, z, r }) => {
  const [cx, cy] = at(x, 0, z)
  const rx = r * pxPerMetre(z)
  return { cx, cy, rx, ry: (rx * 1.6) / z }
})

// ---- overhead: a concrete pole with its knot of cables, wires across, red lanterns ----
const POLE = { x: -3.05, z: 7.8 }
const sag = (z: number, high: number, low: number) => {
  const [ax, ay] = at(-FRONT, high, z)
  const [bx, by] = at(FRONT, high - 0.2, z)
  const [cx, cy] = at(0, 2 * low - high, z)
  return `M${ax.toFixed(1)} ${ay.toFixed(1)}Q${cx.toFixed(1)} ${cy.toFixed(1)} ${bx.toFixed(1)} ${by.toFixed(1)}`
}
const along = (x: number, y0: number, z0: number, y1: number, z1: number) => {
  const [ax, ay] = at(x, y0, z0)
  const [bx, by] = at(x, y1, z1)
  return `M${ax.toFixed(1)} ${ay.toFixed(1)}L${bx.toFixed(1)} ${by.toFixed(1)}`
}
const WIRES = [
  sag(4.2, 6.6, 5.6),
  sag(12.5, 6.2, 5.3),
  sag(19, 6.4, 5.5),
  sag(27, 6.1, 5.4),
  along(-3.05, 7.1, POLE.z, 6.4, 70),
  along(-3.1, 6.8, POLE.z, 6.0, 70),
  along(-3.0, 7.3, 1.2, 7.1, POLE.z),
  along(-3.2, 6.6, 1.2, 6.9, POLE.z),
  along(3.25, 6.5, 1.2, 6.1, 70),
  along(3.2, 6.1, 1.2, 5.8, 70),
].join('')
const LANTERN_Z = 10.4
const LANTERN_WIRE = sag(LANTERN_Z, 5.6, 4.9)
const LANTERNS = [-2.2, -1.1, 0, 1.1, 2.2].map((x) => {
  const y = 4.9 + 0.7 * (x / FRONT) ** 2 - 0.42
  const [cx, cy] = at(x, y, LANTERN_Z)
  return { cx, cy, s: pxPerMetre(LANTERN_Z) }
})

// ---- the people, the train and the bikes, drawn in metres (up is -y) ----

// a tiny plastic stool and a low table, where the street drinks its coffee
function Stools({ u, flip = false, table = true, cup = true }: { u: number; flip?: boolean; table?: boolean; cup?: boolean }) {
  return (
    <g transform={flip ? 'scale(-1 1)' : undefined} {...o} strokeWidth={1.6 * u}>
      <rect x={-0.15} y={-0.3} width={0.3} height={0.3} rx={0.03} fill="#e5484d" />
      <path d="M-0.15 -0.22h0.3" fill="none" />
      {table && (
        <>
          <rect x={0.32} y={-0.44} width={0.42} height={0.06} fill="#3d7fd6" />
          <path d="M0.36 -0.38v0.38M0.7 -0.38v0.38" fill="none" />
          {cup && (
            <>
              <rect x={0.46} y={-0.58} width={0.08} height={0.14} rx={0.01} fill="#7a4a2a" />
              <rect x={0.46} y={-0.58} width={0.08} height={0.04} fill="#f3e2c4" />
            </>
          )}
        </>
      )}
    </g>
  )
}

// someone on a stool facing the track, with their coffee
function Sitter({ u, flip = false, shirt }: { u: number; flip?: boolean; shirt: string }) {
  return (
    <g transform={flip ? 'scale(-1 1)' : undefined} {...o} strokeWidth={1.8 * u}>
      <Stools u={u} />
      <path d="M-0.02 -0.36L0.3 -0.44L0.33 0H0.22L0.21 -0.33L-0.02 -0.27z" fill="#3a3f4a" />
      <rect x={-0.15} y={-0.86} width={0.27} height={0.56} rx={0.1} fill={shirt} />
      <path d="M0.02 -0.72L0.3 -0.6L0.34 -0.66" fill="none" />
      <circle cx={0.0} cy={-0.98} r={0.12} fill="#f2c8a2" />
      <path d="M-0.12 -0.99a0.12 0.12 0 0 1 0.23 -0.04q-0.1 -0.02 -0.23 0.04z" fill="#2b2522" />
    </g>
  )
}

// a flower seller with her shoulder pole and two baskets, under a conical hat (nón lá)
function Vendor({ u }: { u: number }) {
  return (
    <g {...o} strokeWidth={2 * u}>
      <path d="M-0.55 -1.41L-0.68 -0.62M-0.55 -1.41L-0.42 -0.62M0.55 -1.41L0.42 -0.62M0.55 -1.41L0.68 -0.62" fill="none" strokeWidth={1.2 * u} />
      {[-0.55, 0.55].map((x) => (
        <g key={x}>
          <circle cx={x - 0.1} cy={-0.72} r={0.08} fill="#ef7fa8" />
          <circle cx={x + 0.08} cy={-0.74} r={0.08} fill="#ffd23f" />
          <circle cx={x} cy={-0.8} r={0.08} fill="#f8f4ec" />
          <path d={`M${x - 0.19} -0.64h0.38l-0.06 0.28h-0.26z`} fill="#c8a165" />
        </g>
      ))}
      <rect x={-0.13} y={-0.8} width={0.1} height={0.8} fill="#3a3f4a" />
      <rect x={0.03} y={-0.8} width={0.1} height={0.8} fill="#3a3f4a" />
      <path d="M-0.2 -1.38h0.4l-0.03 0.6h-0.34z" fill="#7c5cb0" />
      <rect x={-0.62} y={-1.44} width={1.24} height={0.05} rx={0.02} fill="#a07040" />
      <circle cx={0} cy={-1.5} r={0.11} fill="#f2c8a2" />
      <path d="M0 -1.79L0.31 -1.52H-0.31z" fill="#f1dfa8" />
    </g>
  )
}

// the locomotive, waiting at the end of the street, its two lamps on
function Train({ u, night }: { u: number; night: boolean }) {
  return (
    <g {...o} strokeWidth={1.4 * u}>
      <rect x={-1.2} y={-0.6} width={2.4} height={0.55} fill="#3a3a3a" />
      <rect x={-1.36} y={-3.86} width={2.72} height={3.3} rx={0.3} fill="#2f5d9e" />
      <rect x={-1.36} y={-1.62} width={2.72} height={0.4} fill="#f4f4f4" />
      <rect x={-1.36} y={-1.22} width={2.72} height={0.14} fill="#d64545" />
      <rect x={-1.08} y={-3.3} width={0.94} height={0.8} rx={0.08} fill={night ? '#ffe08a' : '#cfe3f2'} />
      <rect x={0.14} y={-3.3} width={0.94} height={0.8} rx={0.08} fill={night ? '#ffe08a' : '#cfe3f2'} />
      <rect x={-1.3} y={-0.66} width={2.6} height={0.12} fill={INK} />
      <circle cx={-0.82} cy={-0.88} r={0.14} fill="#fff3b0" />
      <circle cx={0.82} cy={-0.88} r={0.14} fill="#fff3b0" />
      <circle cx={0} cy={-3.62} r={0.1} fill="#fff3b0" />
    </g>
  )
}

// the yellow "watch for trains" sign
function TrainSign({ u }: { u: number }) {
  return (
    <g {...o} strokeWidth={1.6 * u}>
      <rect x={-0.035} y={-2.36} width={0.07} height={2.36} fill="#b8b4ad" />
      <path d="M0 -3.08L0.42 -2.34H-0.42z" fill="#d64545" />
      <path d="M0 -2.94L0.31 -2.41H-0.31z" fill="#f6c945" strokeWidth={0} />
      <path d="M-0.15 -2.5h0.26v-0.1h-0.06v-0.06h-0.07v0.06h-0.13z" fill={INK} strokeWidth={0} />
    </g>
  )
}

// coming at you: a red scooter, the rider in a yellow helmet and a face mask
function BikeIn() {
  return (
    <g {...o} strokeWidth={2}>
      <rect x={-0.27} y={-0.76} width={0.54} height={0.42} rx={0.08} fill="#2f3542" />
      <path d="M-0.23 -1.5h0.46l0.03 0.52h-0.52z" fill="#3e7cb1" />
      <path d="M0.17 -1.44L0.25 -1.44L0.37 -1.05L0.29 -1.05z" fill="#3e7cb1" />
      <path d="M-0.17 -1.44L-0.25 -1.44L-0.37 -1.05L-0.29 -1.05z" fill="#3e7cb1" />
      <rect x={-0.07} y={-0.45} width={0.14} height={0.45} rx={0.05} fill={INK} />
      <rect x={-0.13} y={-0.53} width={0.26} height={0.13} rx={0.04} fill="#e05a47" />
      <path d="M-0.2 -0.5L-0.24 -1Q0 -1.09 0.24 -1L0.2 -0.5z" fill="#e05a47" />
      <ellipse cx={0} cy={-0.88} rx={0.085} ry={0.06} fill="#fff3b0" />
      <rect x={-0.37} y={-1.08} width={0.74} height={0.05} rx={0.02} fill={INK} />
      <path d="M-0.22 -1.06L-0.29 -1.27M0.22 -1.06L0.29 -1.27" fill="none" strokeWidth={1.2} />
      <ellipse cx={-0.3} cy={-1.3} rx={0.05} ry={0.035} fill="#cfe3f2" strokeWidth={1.2} />
      <ellipse cx={0.3} cy={-1.3} rx={0.05} ry={0.035} fill="#cfe3f2" strokeWidth={1.2} />
      <circle cx={0} cy={-1.64} r={0.15} fill="#ffd23f" />
      <ellipse cx={0} cy={-1.6} rx={0.095} ry={0.085} fill="#f2c8a2" />
      <path d="M-0.09 -1.58q0.09 0.12 0.18 0l-0.01 0.06q-0.08 0.07 -0.16 0z" fill="#9fc7e8" strokeWidth={1.2} />
    </g>
  )
}

// riding away: a blue scooter, a passenger in a conical hat behind the rider
function BikeOut() {
  return (
    <g {...o} strokeWidth={2}>
      <circle cx={0} cy={-1.74} r={0.14} fill="#f3f3f3" />
      <rect x={-0.07} y={-0.42} width={0.14} height={0.42} rx={0.05} fill={INK} />
      <rect x={-0.31} y={-0.92} width={0.09} height={0.46} rx={0.04} fill="#2c3e50" />
      <rect x={0.22} y={-0.92} width={0.09} height={0.46} rx={0.04} fill="#2c3e50" />
      <path d="M-0.22 -0.45Q-0.26 -0.85 -0.12 -0.93H0.12Q0.26 -0.85 0.22 -0.45z" fill="#3b82f6" />
      <rect x={-0.09} y={-0.75} width={0.18} height={0.07} rx={0.02} fill="#ef4444" />
      <rect x={-0.08} y={-0.6} width={0.16} height={0.1} fill="#fff" strokeWidth={1.2} />
      <path d="M-0.21 -1.42h0.42l-0.02 0.52h-0.38z" fill="#e86f9a" />
      <path d="M0 -1.73L0.31 -1.45H-0.31z" fill="#f1dfa8" />
    </g>
  )
}

// a bike's own lights, drawn over the night's dark: the headlight, or the tail light
function BikeLight({ kind, uid }: { kind: 'in' | 'out'; uid: string }) {
  return kind === 'in' ? (
    <g>
      <ellipse cx={0} cy={-0.05} rx={0.7} ry={0.12} fill="#fff2b0" opacity={0.35} />
      <circle cx={0} cy={-0.88} r={0.42} fill={`url(#glow${uid})`} />
      <ellipse cx={0} cy={-0.88} rx={0.085} ry={0.06} fill="#fffbe0" />
    </g>
  ) : (
    <g>
      <circle cx={0} cy={-0.72} r={0.3} fill={`url(#redglow${uid})`} />
      <rect x={-0.09} y={-0.75} width={0.18} height={0.07} rx={0.02} fill="#ff6b6b" />
    </g>
  )
}

// pot plants by the doors
function Plant({ u, leaf }: { u: number; leaf: string }) {
  return (
    <g {...o} strokeWidth={1.6 * u}>
      <circle cx={-0.16} cy={-0.62} r={0.2} fill={leaf} />
      <circle cx={0.16} cy={-0.6} r={0.19} fill={leaf} />
      <circle cx={0} cy={-0.82} r={0.22} fill={leaf} />
      <path d="M-0.2 -0.42h0.4l-0.05 0.42h-0.3z" fill="#c8693f" />
    </g>
  )
}
const PLANTS = [
  { x: -3.05, z: 3.1, leaf: '#5fae62' },
  { x: 3.05, z: 12.6, leaf: '#4f9d58' },
  { x: -3.05, z: 12.8, leaf: '#6cbf6a' },
  { x: 3.05, z: 17.5, leaf: '#5fae62' },
]

const SITTERS = [
  { x: SPOTS.sitter.x, z: SPOTS.sitter.z, flip: false, shirt: '#e08a2e' },
  { x: -2.7, z: 10, flip: false, shirt: '#3f8f5a' },
  { x: 2.7, z: 14.5, flip: true, shirt: '#d9534f' },
]
const STOOLS = [
  { x: -2.6, z: 15.5, flip: false },
  { x: -2.75, z: 21, flip: false },
  { x: 2.7, z: 20, flip: true },
  { x: 2.75, z: 26, flip: true },
]

export const StreetScene = memo(function StreetScene({ weather }: { weather: SceneWeather }) {
  const uid = useId().replace(/:/g, '')
  const delays = useMoverDelays()
  const night = weather === 'night'
  const snow = weather === 'snow'
  const rain = weather === 'rain'
  const tint = TINT[weather]
  const [concrete, ballast, sleeper] = GROUND[snow ? 'snow' : rain ? 'rain' : 'dry']
  const [poleX, poleY] = at(POLE.x, 0, POLE.z)
  const poleS = pxPerMetre(POLE.z)
  return (
    <svg className="lp-street" viewBox="0 0 1280 720" preserveAspectRatio="xMidYMid slice" aria-hidden="true">
      <defs>
        <pattern id={`rain${uid}`} width={64} height={96} patternUnits="userSpaceOnUse">
          <path d="M12 0l-7 26M44 48l-7 26M30 70l-5 18" stroke="#e6eeff" strokeWidth={2.2} strokeLinecap="round" opacity={0.8} />
        </pattern>
        <pattern id={`snow${uid}`} width={96} height={96} patternUnits="userSpaceOnUse">
          <circle cx={14} cy={18} r={4} fill="#fff" />
          <circle cx={62} cy={40} r={3} fill="#fff" />
          <circle cx={34} cy={74} r={5} fill="#fff" />
          <circle cx={84} cy={86} r={2.6} fill="#fff" />
        </pattern>
        <linearGradient id={`fog${uid}`} x1="0" y1="0" x2="0" y2="1">
          <stop offset="0" stopColor="#f4f5f6" stopOpacity={0.62} />
          <stop offset="0.6" stopColor="#f4f5f6" stopOpacity={0.7} />
          <stop offset="1" stopColor="#f4f5f6" stopOpacity={0.25} />
        </linearGradient>
        {/* the far end disappears first */}
        <radialGradient id={`deep${uid}`} cx="640" cy="372" r="520" gradientUnits="userSpaceOnUse">
          <stop offset="0" stopColor="#f4f5f6" stopOpacity={0.95} />
          <stop offset="1" stopColor="#f4f5f6" stopOpacity={0} />
        </radialGradient>
        <radialGradient id={`glow${uid}`}>
          <stop offset="0" stopColor="#ffd565" stopOpacity={0.8} />
          <stop offset="1" stopColor="#ffd565" stopOpacity={0} />
        </radialGradient>
        <radialGradient id={`redglow${uid}`}>
          <stop offset="0" stopColor="#ff5a5a" stopOpacity={0.75} />
          <stop offset="1" stopColor="#ff5a5a" stopOpacity={0} />
        </radialGradient>
        {tint && (
          <filter id={`tint${uid}`} x="0" y="0" width="1280" height="720" filterUnits="userSpaceOnUse" colorInterpolationFilters="sRGB">
            <feColorMatrix type="matrix" values={tintMatrix(tint)} />
          </filter>
        )}
        <linearGradient id={`beam${uid}`} x1="0" y1="0" x2="0" y2="1">
          <stop offset="0" stopColor="#fff2b0" stopOpacity={0.6} />
          <stop offset="1" stopColor="#fff2b0" stopOpacity={0} />
        </linearGradient>
      </defs>

      <rect width={1280} height={720} fill={SKY[weather]} />
      {weather === 'clear' && <circle cx={640} cy={92} r={40} fill="#FFD666" stroke={INK} strokeWidth={2.5} />}
      {night && <path d="M668 62a36 36 0 1 0 20 64a29 29 0 1 1-20-64z" fill="#FFF2D0" stroke={INK} strokeWidth={2.5} />}

      {/* the ground: concrete to the house fronts, ballast, sleepers, rails */}
      <polygon points={onGround(-FRONT, FRONT, 1, 400)} fill={concrete} />
      <polygon points={onGround(-1.05, 1.05, 1, 400)} fill={ballast} />
      {SLEEPERS.map((s) => (
        <polygon key={s.z} points={s.pts} fill={sleeper} stroke={INK} strokeWidth={s.w} strokeLinejoin="round" />
      ))}
      {RAILS.map((r) => (
        <polygon key={r.x} points={r.pts} fill="#6b7079" stroke={INK} strokeWidth={1.2} strokeLinejoin="round" />
      ))}
      <path d={RAIL_SHINE.join('')} stroke={rain ? '#f4f7fb' : '#d5d9de'} strokeWidth={rain ? 2.2 : 1.4} fill="none" />
      {rain && PUDDLES.map((p) => <ellipse key={`${p.cx}`} cx={p.cx} cy={p.cy} rx={p.rx} ry={p.ry} fill="#cfe0ff" opacity={0.35} />)}

      {/* the houses, far to near */}
      {HOUSES.map((h) => (
        <g key={h.key} stroke={INK} strokeLinejoin="round">
          {h.side && <polygon points={h.side.pts} fill={h.side.fill} strokeWidth={h.side.w} />}
          <polygon points={h.wall.pts} fill={h.wall.fill} strokeWidth={h.wall.w} />
          <polygon points={h.cap.pts} fill={h.cap.fill} strokeWidth={h.cap.w} />
          {snow && <polygon points={h.snowCap.pts} fill="#fff" strokeWidth={h.snowCap.w * 0.8} />}
          {h.shop && <polygon points={h.shop.pts} fill={h.shop.fill} strokeWidth={h.shop.w} />}
          {h.roll && <polygon points={h.roll.pts} fill={h.roll.fill} strokeWidth={h.roll.w * 0.8} />}
          {h.windows.map((w) => (
            <polygon key={w.pts} points={w.pts} fill={w.fill} strokeWidth={w.w * 0.8} />
          ))}
          {h.shutters.map((s) => (
            <polygon key={s.pts} points={s.pts} fill={s.fill} strokeWidth={s.w * 0.8} />
          ))}
          {h.balconies.map((b) => (
            <g key={b.floor.pts}>
              <polygon points={b.floor.pts} fill={b.floor.fill} strokeWidth={b.floor.w * 0.8} />
              <path d={b.bars} fill="none" strokeWidth={b.floor.w * 0.6} />
              <polygon points={b.rail.pts} fill={b.rail.fill} strokeWidth={b.rail.w * 0.7} />
              <circle cx={b.plant[0]} cy={b.plant[1]} r={b.r} fill="#5fae62" strokeWidth={b.floor.w * 0.7} />
            </g>
          ))}
          {h.awning && <polygon points={h.awning.pts} fill={h.awning.fill} strokeWidth={h.awning.w} />}
          {snow && h.snowAwning && <polygon points={h.snowAwning.pts} fill="#fff" strokeWidth={h.snowAwning.w * 0.8} />}
        </g>
      ))}

      {/* the weather's light over the street; what stands in it is tinted the same way below */}
      {tint && <rect width={1280} height={720} fill={tint[0]} opacity={tint[1]} />}
      {night && (
        <g>
          {HOUSES.flatMap((h) => h.windows.filter((w) => w.lit)).map((w) => (
            <polygon key={w.pts} points={w.pts} fill="#ffd565" stroke={INK} strokeWidth={w.w * 0.8} strokeLinejoin="round" />
          ))}
          {HOUSES.filter((h) => h.shop).map((h) => (
            <polygon key={h.key} points={h.shop!.pts} fill="#f0a956" opacity={0.7} />
          ))}
          <polygon points={onGround(-1.3, 1.3, 9, 35.5)} fill={`url(#beam${uid})`} />
        </g>
      )}

      <g filter={tint ? `url(#tint${uid})` : undefined}>
        {/* the train at the end, the sign, the pole */}
        <g transform={place(SPOTS.train.x, SPOTS.train.z)}>
          <Train u={1 / pxPerMetre(SPOTS.train.z)} night={night} />
        </g>
        <g transform={`translate(${poleX.toFixed(1)} ${poleY.toFixed(1)}) scale(${poleS.toFixed(3)})`} {...o} strokeWidth={2 / poleS}>
          <path d="M-0.16 0L-0.1 -8.6H0.1L0.16 0z" fill="#b8b4ad" />
          <rect x={-0.5} y={-7.6} width={1} height={0.12} fill="#8d8981" />
          <path
            d="M-0.3 -7.1c0.4 -0.3 0.6 0.3 0.2 0.4s-0.6 -0.5 -0.1 -0.6 0.7 0.4 0.3 0.6 -0.7 -0.1 -0.4 -0.5M-0.2 -6.6c0.5 0.1 0.5 0.5 0 0.4s-0.3 -0.6 0.2 -0.5"
            fill="none"
            strokeWidth={1.4 / poleS}
          />
        </g>
        <g transform={place(SPOTS.sign.x, SPOTS.sign.z)}>
          <TrainSign u={1 / pxPerMetre(SPOTS.sign.z)} />
        </g>

        {PLANTS.map((p) => (
          <g key={`${p.x},${p.z}`} transform={place(p.x, p.z)}>
            <Plant u={1 / pxPerMetre(p.z)} leaf={p.leaf} />
          </g>
        ))}
        {/* coffee on tiny stools, both sides of the track */}
        {STOOLS.map((s) => (
          <g key={`${s.x},${s.z}`} transform={place(s.x, s.z)}>
            <Stools u={1 / pxPerMetre(s.z)} flip={s.flip} cup={false} />
          </g>
        ))}
        {SITTERS.map((s) => (
          <g key={`${s.x},${s.z}`} transform={place(s.x, s.z)}>
            <Sitter u={1 / pxPerMetre(s.z)} flip={s.flip} shirt={s.shirt} />
          </g>
        ))}
        <g transform={place(SPOTS.vendor.x, SPOTS.vendor.z)}>
          <Vendor u={1 / pxPerMetre(SPOTS.vendor.z)} />
        </g>

        {/* the motorbikes, riding through */}
        {MOVERS.map((m) => (
          <g key={m.id} className={m.id} transform={place(m.x, m.rest)} style={{ animationDelay: delays[m.id] }}>
            {m.id === 'lp-moto-in' ? <BikeIn /> : <BikeOut />}
          </g>
        ))}

        {/* overhead: the wires, the lanterns */}
        <path d={WIRES} fill="none" stroke={INK} strokeWidth={1.6} />
        <path d={LANTERN_WIRE} fill="none" stroke={INK} strokeWidth={1.4} />
        {LANTERNS.map((l) => (
          <g key={l.cx} transform={`translate(${l.cx.toFixed(1)} ${l.cy.toFixed(1)}) scale(${l.s.toFixed(3)})`} {...o} strokeWidth={1.6 / l.s}>
            <path d="M0 -0.42v0.18M0 0.26v0.16" fill="none" strokeWidth={1.2 / l.s} stroke="#d9a520" />
            <rect x={-0.07} y={-0.27} width={0.14} height={0.05} fill="#d9a520" />
            <ellipse cx={0} cy={0} rx={0.17} ry={0.23} fill="#e5484d" />
            <rect x={-0.07} y={0.22} width={0.14} height={0.05} fill="#d9a520" />
          </g>
        ))}
      </g>

      {night && (
        <g>
          {LANTERNS.map((l) => (
            <g key={l.cx}>
              <circle cx={l.cx} cy={l.cy} r={l.s * 0.75} fill={`url(#redglow${uid})`} />
              <ellipse cx={l.cx} cy={l.cy} rx={l.s * 0.17} ry={l.s * 0.23} fill="#ff6b5e" stroke={INK} strokeWidth={1.6} />
            </g>
          ))}
          <g transform={place(SPOTS.train.x, SPOTS.train.z)}>
            <circle cx={-0.82} cy={-0.88} r={0.7} fill={`url(#glow${uid})`} />
            <circle cx={0.82} cy={-0.88} r={0.7} fill={`url(#glow${uid})`} />
          </g>
          {MOVERS.map((m) => (
            <g key={m.id} className={m.id} transform={place(m.x, m.rest)} style={{ animationDelay: delays[m.id] }}>
              <BikeLight kind={m.id === 'lp-moto-in' ? 'in' : 'out'} uid={uid} />
            </g>
          ))}
        </g>
      )}

      {snow && <rect x={0} y={-96} width={1280} height={912} fill={`url(#snow${uid})`} className="lp-snowfall" />}

      {rain && <rect x={0} y={-96} width={1280} height={912} fill={`url(#rain${uid})`} className="lp-rainfall" />}

      {weather === 'fog' && (
        <g>
          <rect width={1280} height={720} fill={`url(#deep${uid})`} />
          <rect width={1280} height={720} fill={`url(#fog${uid})`} />
        </g>
      )}
    </svg>
  )
})
