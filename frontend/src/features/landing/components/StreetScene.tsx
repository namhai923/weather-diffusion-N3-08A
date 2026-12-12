import { useId } from 'react'
import { INK } from './drawing'
import type { SceneWeather } from './street'

// A drawn street (no real photo: BDD100K images are not ours to publish) in one weather. The
// shapes never move between weathers, only the light and the weather on top, which is the
// point the hero makes. Its labeled objects are LABEL_BOXES (street.ts).
const o = { stroke: INK, strokeWidth: 2.5, strokeLinejoin: 'round', strokeLinecap: 'round' } as const

const SKY: Record<SceneWeather, string> = { clear: '#9CCBF0', rain: '#8592a8', fog: '#c9d1da', snow: '#cfd8e2', night: '#2b3566' }
const TINT: Partial<Record<SceneWeather, [string, number]>> = {
  rain: ['#24324f', 0.32],
  snow: ['#e9eef5', 0.12],
  night: ['#0b1030', 0.6],
}

const BUILDINGS = [
  { x: 0, y: 150, w: 200, h: 370, fill: '#d98b6a' },
  { x: 200, y: 250, w: 180, h: 250, fill: '#f3c98b' },
  { x: 380, y: 330, w: 140, h: 150, fill: '#c9d6e6' },
  { x: 760, y: 320, w: 140, h: 160, fill: '#c9d6e6' },
  { x: 900, y: 220, w: 180, h: 285, fill: '#e8d8b8' },
  { x: 1080, y: 120, w: 200, h: 410, fill: '#a9c1d9' },
]

// window grid of a building: [x, y] of each window
function windows(b: (typeof BUILDINGS)[number]) {
  const out: [number, number][] = []
  for (let y = b.y + 26; y < b.y + b.h - 50; y += 52)
    for (let x = b.x + 22; x < b.x + b.w - 30; x += 46) out.push([x, y])
  return out
}

export function StreetScene({ weather }: { weather: SceneWeather }) {
  const uid = useId().replace(/:/g, '')
  const night = weather === 'night'
  const snow = weather === 'snow'
  const tint = TINT[weather]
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
          <stop offset="0" stopColor="#f4f5f6" stopOpacity={0.72} />
          <stop offset="0.64" stopColor="#f4f5f6" stopOpacity={0.86} />
          <stop offset="1" stopColor="#f4f5f6" stopOpacity={0.32} />
        </linearGradient>
        <radialGradient id={`glow${uid}`}>
          <stop offset="0" stopColor="#ffd565" stopOpacity={0.75} />
          <stop offset="1" stopColor="#ffd565" stopOpacity={0} />
        </radialGradient>
        <linearGradient id={`beam${uid}`} x1="0" y1="0" x2="1" y2="0">
          <stop offset="0" stopColor="#fff2b0" stopOpacity={0.7} />
          <stop offset="1" stopColor="#fff2b0" stopOpacity={0} />
        </linearGradient>
      </defs>

      <rect width={1280} height={720} fill={SKY[weather]} />
      {weather === 'clear' && <circle cx={640} cy={150} r={46} fill="#FFD666" {...o} />}
      {night && <path d="M668 118a40 40 0 1 0 22 70a32 32 0 1 1-22-70z" fill="#FFF2D0" {...o} />}

      {BUILDINGS.map((b) => (
        <g key={b.x}>
          <rect x={b.x} y={b.y} width={b.w} height={b.h} fill={b.fill} {...o} />
          {windows(b).map(([x, y]) => (
            <rect key={`${x},${y}`} x={x} y={y} width={22} height={28} rx={3} fill="#e4f1fb" {...o} strokeWidth={2} />
          ))}
        </g>
      ))}

      {/* sidewalk, road, lane marks */}
      <rect x={0} y={478} width={1280} height={242} fill="#d9d4cc" {...o} />
      <path d="M582 480h116l582 240H0z" fill="#8a8f99" {...o} />
      <path d="M638 492h4v12h-4zM636 532h8v26h-8zM633 596h14v46h-14zM630 690h20v30h-20z" fill="#fff" />

      {/* tree, street lamp, traffic light */}
      <path d="M120 600v-90" {...o} strokeWidth={10} stroke="#7a5236" />
      <circle cx={120} cy={480} r={62} fill="#6fbf73" {...o} />
      <path d="M470 520V340h28" fill="none" {...o} strokeWidth={5} />
      <rect x={490} y={334} width={30} height={14} rx={5} fill="#f3f3f3" {...o} strokeWidth={2} />
      <path d="M1000 600V388" {...o} strokeWidth={6} />
      <rect x={984} y={300} width={32} height={84} rx={8} fill="#3a3a3a" {...o} />
      <circle cx={1000} cy={316} r={9} fill="#ef4444" />
      <circle cx={1000} cy={342} r={9} fill="#5b5b5b" />
      <circle cx={1000} cy={368} r={9} fill="#5b5b5b" />

      {/* far car */}
      <rect x={618} y={480} width={44} height={18} rx={6} fill="#cbd5e1" {...o} strokeWidth={2} />
      <rect x={604} y={494} width={72} height={24} rx={7} fill="#f59e0b" {...o} strokeWidth={2} />
      <circle cx={620} cy={519} r={6} fill={INK} />
      <circle cx={660} cy={519} r={6} fill={INK} />

      {/* main car */}
      <path d="M356 586l24-56a14 14 0 0 1 13-9h140a14 14 0 0 1 12 7l34 58z" fill="#bfe0f7" {...o} />
      <path d="M462 522v64" {...o} />
      <rect x={300} y={582} width={320} height={82} rx={20} fill="#5b8def" {...o} />
      <rect x={604} y={604} width={16} height={12} rx={3} fill="#fff2b0" {...o} strokeWidth={2} />
      <rect x={300} y={604} width={12} height={12} rx={3} fill="#ef4444" {...o} strokeWidth={2} />
      <circle cx={372} cy={662} r={26} fill={INK} />
      <circle cx={548} cy={662} r={26} fill={INK} />
      <circle cx={372} cy={662} r={9} fill="#bbb" />
      <circle cx={548} cy={662} r={9} fill="#bbb" />

      {/* pedestrian */}
      <path d="M1140 584l-6 58M1160 584l6 58" {...o} strokeWidth={8} />
      <rect x={1132} y={516} width={36} height={72} rx={15} fill="#db7810" {...o} />
      <circle cx={1150} cy={498} r={17} fill="#f5c9a5" {...o} />

      {tint && <rect width={1280} height={720} fill={tint[0]} opacity={tint[1]} />}

      {night && (
        <g>
          {BUILDINGS.flatMap((b) => windows(b))
            .filter((_, i) => i % 3 !== 1)
            .map(([x, y]) => (
              <rect key={`${x},${y}`} x={x} y={y} width={22} height={28} rx={3} fill="#ffd565" {...o} strokeWidth={2} />
            ))}
          <circle cx={505} cy={350} r={90} fill={`url(#glow${uid})`} />
          <rect x={490} y={334} width={30} height={14} rx={5} fill="#fff2b0" {...o} strokeWidth={2} />
          <path d="M620 600l300-46v112z" fill={`url(#beam${uid})`} />
          <rect x={604} y={604} width={16} height={12} rx={3} fill="#fffbe0" {...o} strokeWidth={2} />
          <circle cx={1000} cy={316} r={22} fill="#ef4444" opacity={0.35} />
          <circle cx={1000} cy={316} r={9} fill="#ff6b6b" />
        </g>
      )}

      {snow && (
        <g>
          {BUILDINGS.map((b) => (
            <rect key={b.x} x={b.x - 4} y={b.y - 8} width={b.w + 8} height={16} rx={8} fill="#fff" {...o} strokeWidth={2} />
          ))}
          <rect x={0} y={478} width={1280} height={242} fill="#f6f8fb" opacity={0.85} />
          <path d="M582 480h116l582 240H0z" fill="#e3e8ef" opacity={0.85} />
          <path d="M600 482L330 720M670 482L560 720M700 482L860 720" stroke="#b8c2cf" strokeWidth={6} opacity={0.7} />
          <path d="M376 529a14 14 0 0 1 13-9h148a14 14 0 0 1 12 7z" fill="#fff" {...o} strokeWidth={2} />
          <ellipse cx={120} cy={430} rx={48} ry={16} fill="#fff" {...o} strokeWidth={2} />
          <rect x={0} y={-96} width={1280} height={912} fill={`url(#snow${uid})`} className="lp-snowfall" />
        </g>
      )}

      {weather === 'rain' && (
        <g>
          <ellipse cx={460} cy={704} rx={170} ry={12} fill="#cfe0ff" opacity={0.25} />
          <ellipse cx={860} cy={650} rx={90} ry={8} fill="#cfe0ff" opacity={0.3} />
          <ellipse cx={240} cy={690} rx={70} ry={7} fill="#cfe0ff" opacity={0.3} />
          <rect x={0} y={-96} width={1280} height={912} fill={`url(#rain${uid})`} className="lp-rainfall" />
        </g>
      )}

      {weather === 'fog' && <rect width={1280} height={720} fill={`url(#fog${uid})`} />}
    </svg>
  )
}
