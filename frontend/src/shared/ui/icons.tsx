// WeatherGen's own icon set: 64-unit grid, dark outline, flat fills, friendly faces.
// Decorative only (aria-hidden); the text next to an icon carries the meaning.
import type { ReactNode } from 'react'
import type { WeatherIconName } from '../lib/presets'

const INK = '#1F1F1F'
const outline = { stroke: INK, strokeWidth: 2.5, strokeLinejoin: 'round', strokeLinecap: 'round' } as const
const CLOUD = 'M14 46h34a11 11 0 0 0 0-22 15 15 0 0 0-29 4 9 9 0 0 0-5 18z'
const RAYS = 'M32 5v7M32 52v7M5 32h7M52 32h7M12.9 12.9l5 5M46.1 46.1l5 5M51.1 12.9l-5 5M17.9 46.1l-5 5'

// the names are the presets' (shared/lib/presets): weathers and times of day carry their icon
export type { WeatherIconName }

function Face({ x, y, s = 1 }: { x: number; y: number; s?: number }) {
  const e = 4.5 * s
  return (
    <g>
      <circle cx={x - e} cy={y} r={1.8 * s} fill={INK} />
      <circle cx={x + e} cy={y} r={1.8 * s} fill={INK} />
      <path
        d={`M${x - 2.6 * s} ${y + 3.6 * s}q${2.6 * s} ${2.4 * s} ${5.2 * s} 0`}
        fill="none"
        stroke={INK}
        strokeWidth={1.8 * s}
        strokeLinecap="round"
      />
      <circle cx={x - 8.5 * s} cy={y + 3 * s} r={2 * s} fill="#FFB4A8" />
      <circle cx={x + 8.5 * s} cy={y + 3 * s} r={2 * s} fill="#FFB4A8" />
    </g>
  )
}

const Cloud = ({ fill = '#FFFFFF', dy = 0 }: { fill?: string; dy?: number }) => (
  <path transform={`translate(0 ${dy})`} d={CLOUD} fill={fill} {...outline} />
)

const Drops = ({ xs, y = 44 }: { xs: number[]; y?: number }) => (
  <g fill="none" stroke="#3B82F6" strokeWidth={4} strokeLinecap="round">
    {xs.map((x) => (
      <path key={x} d={`M${x} ${y}l-3 9`} />
    ))}
  </g>
)

const Flake = ({ x, y }: { x: number; y: number }) => (
  <path
    transform={`translate(${x} ${y})`}
    d="M0 -4v8M-3.5 -2l7 4M-3.5 2l7 -4"
    fill="none"
    stroke={INK}
    strokeWidth={2}
    strokeLinecap="round"
  />
)

const ART: Record<WeatherIconName, (face: boolean) => ReactNode> = {
  clear: (f) => (
    <>
      <path d={RAYS} fill="none" {...outline} />
      <circle cx={32} cy={32} r={14} fill="#FFD666" {...outline} />
      {f && <Face x={32} y={31} s={0.9} />}
    </>
  ),
  'partly-cloudy': (f) => (
    <>
      <path d="M24 6v5M8 22h5M12.7 10.7l3.5 3.5M35.3 10.7l-3.5 3.5" fill="none" {...outline} />
      <circle cx={24} cy={23} r={10} fill="#FFD666" {...outline} />
      <Cloud dy={4} />
      {f && <Face x={32} y={40} s={0.85} />}
    </>
  ),
  overcast: (f) => (
    <>
      {/* back cloud; its outline must stay inside the 64-unit box (it was cut off at the left) */}
      <path transform="translate(-2.5 -8.5) scale(.8)" d={CLOUD} fill="#C9D3E0" {...outline} />
      <Cloud dy={2} />
      {f && <Face x={31} y={38} s={0.85} />}
    </>
  ),
  rain: (f) => (
    <>
      <Cloud dy={-6} />
      <Drops xs={[22, 33, 44]} />
      {f && <Face x={31} y={30} s={0.85} />}
    </>
  ),
  'heavy-rain': (f) => (
    <>
      <Cloud fill="#AEB9C8" dy={-8} />
      <Drops xs={[18, 26, 34, 42, 50]} y={42} />
      {f && <Face x={31} y={28} s={0.85} />}
    </>
  ),
  fog: (f) => (
    <>
      <Cloud dy={-8} />
      <path d="M10 46h44M16 53h36M10 60h30" fill="none" stroke="#8A86A6" strokeWidth={4} strokeLinecap="round" />
      {f && <Face x={31} y={28} s={0.85} />}
    </>
  ),
  snow: (f) => (
    <>
      <Cloud fill="#F2F8FF" dy={-8} />
      <Flake x={20} y={50} />
      <Flake x={32} y={57} />
      <Flake x={44} y={50} />
      {f && <Face x={31} y={28} s={0.85} />}
    </>
  ),
  wet: (f) => (
    <>
      <path d="M32 8q12 15 12 24a12 12 0 0 1-24 0q0-9 12-24z" fill="#9CC7FF" {...outline} />
      <ellipse cx={32} cy={55} rx={22} ry={5} fill="#CFE3FF" {...outline} />
      {f && <Face x={32} y={33} s={0.8} />}
    </>
  ),
  dusk: (f) => (
    <>
      <path d="M32 14v6M14 24l4 4M50 24l-4 4" fill="none" {...outline} />
      <path d="M12 46a20 20 0 0 1 40 0z" fill="#F08A24" {...outline} />
      <path d="M6 46h52M14 54h36" fill="none" {...outline} />
      {f && <Face x={32} y={39} s={0.8} />}
    </>
  ),
  night: (f) => (
    <>
      <path d="M38 8a24 24 0 1 0 18 34A19 19 0 0 1 38 8z" fill="#FFD666" {...outline} />
      <path
        d="M50 10l1.5 3.5 3.5 1.5-3.5 1.5-1.5 3.5-1.5-3.5-3.5-1.5 3.5-1.5z"
        fill="#FFFFFF"
        stroke={INK}
        strokeWidth={1.8}
        strokeLinejoin="round"
      />
      {f && <Face x={28} y={36} s={0.9} />}
    </>
  ),
}

// Faces are dropped below 32 px, where they turn into noise.
export function WeatherIcon({ name, size = 64 }: { name: WeatherIconName; size?: number }) {
  return (
    <svg width={size} height={size} viewBox="0 0 64 64" aria-hidden="true" className="weather-icon">
      {ART[name](size >= 32)}
    </svg>
  )
}

// The cloud mascot: logo, greeting and empty states.
export function Mascot({ size = 64 }: { size?: number }) {
  return (
    <svg width={size} height={(size * 52) / 64} viewBox="0 0 64 52" aria-hidden="true">
      <path d={CLOUD} fill="#FFFFFF" {...outline} strokeWidth={3} />
      <Face x={31} y={36} s={1} />
    </svg>
  )
}

export function Logo() {
  return (
    // viewBox fitted so the box centre is the cloud body's centre (x 21, y 21.5; the sun pokes
    // out above, hence overflow visible): the logo is centred in the folded sidebar and the
    // cloud, not the sun, lines up with the word beside it
    <svg width={42} height={37} viewBox="0 3 42 37" overflow="visible" aria-hidden="true">
      <circle cx={30} cy={11} r={8} fill="#FFC53D" stroke={INK} strokeWidth={2} />
      <path
        d="M6 32h26a8 8 0 0 0 0-16 11 11 0 0 0-21 3 7 7 0 0 0-5 13z"
        fill="#FFFFFF"
        stroke={INK}
        strokeWidth={2.5}
        strokeLinejoin="round"
      />
      <circle cx={16} cy={24} r={1.8} fill={INK} />
      <circle cx={25} cy={24} r={1.8} fill={INK} />
      <path d="M18 27.4q2.5 2.3 5 0" fill="none" stroke={INK} strokeWidth={1.8} strokeLinecap="round" />
      <circle cx={12.6} cy={27.2} r={1.8} fill="#FFB4A8" />
      <circle cx={28.4} cy={27.2} r={1.8} fill="#FFB4A8" />
    </svg>
  )
}

// Small line icons for navigation and buttons (24 px grid).
const line = { fill: 'none', stroke: 'currentColor', strokeWidth: 2, strokeLinecap: 'round', strokeLinejoin: 'round' } as const

const NAV_PATHS = {
  generate: <path d="M4 15h10a4 4 0 0 0 0-8 5.5 5.5 0 0 0-10.5 2A3 3 0 0 0 4 15z" />,
  batch: (
    <>
      <rect x={3} y={6} width={11} height={11} rx={2} />
      <path d="M6 3h9a2 2 0 0 1 2 2v9" />
    </>
  ),
  review: (
    <>
      <path d="M3 10s2.5-5 7-5 7 5 7 5-2.5 5-7 5-7-5-7-5z" />
      <circle cx={10} cy={10} r={2.2} />
    </>
  ),
}

export function NavIcon({ name }: { name: keyof typeof NAV_PATHS }) {
  return (
    <svg width={20} height={20} viewBox="0 0 20 20" aria-hidden="true" {...line}>
      {NAV_PATHS[name]}
    </svg>
  )
}

export function ArrowIcon() {
  return (
    <svg width={22} height={22} viewBox="0 0 24 24" aria-hidden="true" {...line}>
      <path d="M4 12h15M13 6l6 6-6 6" />
    </svg>
  )
}
