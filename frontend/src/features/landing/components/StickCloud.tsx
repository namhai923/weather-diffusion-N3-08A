import type { ReactNode } from 'react'
import { CLOUD, INK, line } from './drawing'

// The cloud mascot with stick arms and legs, for the landing page's drawings. Drawn in the
// mascot's 64-unit box, placed with x / y / s. A limb is [angle, swing?, seconds?]: the angle
// turns it from pointing down (clockwise, degrees), the swing is SMIL rotate values
// ("25;-15;25"). Moving parts are drawn only when `motion` is on (reduced motion: still).

const MOUTHS = {
  smile: 'M28.4 39.6q2.6 2.4 5.2 0',
  grin: 'M27 41q4 5 8 0',
  flat: 'M28 40.6h6',
  sad: 'M27.6 41.6q3.4-3.4 6.8 0',
  o: 'M31 41.4a1.6 1.6 0 1 0 0.01 0',
}

export type Limb = [angle: number, swing?: string, seconds?: number]

function Spin({ values, dur, x, y, delay = 0 }: { values: string; dur: number; x: number; y: number; delay?: number }) {
  return (
    <animateTransform
      attributeName="transform"
      type="rotate"
      values={values
        .split(';')
        .map((v) => `${v} ${x} ${y}`)
        .join(';')}
      dur={`${dur}s`}
      begin={`${delay}s`}
      repeatCount="indefinite"
    />
  )
}

function Stick({ x, y, len, limb, foot, delay, motion }: { x: number; y: number; len: number; limb: Limb; foot?: boolean; delay?: number; motion: boolean }) {
  const [angle, swing, dur = 1.2] = limb
  return (
    <g transform={`rotate(${angle} ${x} ${y})`}>
      <g>
        {motion && swing && <Spin values={swing} dur={dur} x={x} y={y} delay={delay} />}
        <path d={`M${x} ${y}v${len}`} fill="none" {...line} />
        {foot ? (
          <ellipse cx={x + 2} cy={y + len + 1} rx={4} ry={2.4} fill={INK} />
        ) : (
          <circle cx={x} cy={y + len + 1.5} r={2.6} fill="#fff" {...line} strokeWidth={2} />
        )}
      </g>
    </g>
  )
}

export function StickCloud({
  x = 0,
  y = 0,
  s = 3,
  armL = [20],
  armR = [-20],
  legL = [6],
  legR = [-6],
  mouth = 'smile',
  bob = 0,
  shiftyEyes = false,
  eyes,
  behind,
  front,
  motion,
}: {
  x?: number
  y?: number
  s?: number
  armL?: Limb
  armR?: Limb
  legL?: Limb
  legR?: Limb
  mouth?: keyof typeof MOUTHS
  bob?: number // body bobs up by this much, in mascot units
  shiftyEyes?: boolean // the eyes glance left and right
  eyes?: { x: number; y: number } // eyes moved by this much (the loop: they follow the dot)
  behind?: ReactNode // held in the left hand, behind the body
  front?: ReactNode // in front of the body
  motion: boolean
}) {
  return (
    <g transform={`translate(${x} ${y}) scale(${s})`}>
      <g>
        {motion && bob > 0 && (
          <animateTransform attributeName="transform" type="translate" values={`0 0;0 -${bob};0 0`} dur="0.9s" repeatCount="indefinite" />
        )}
        <Stick x={27} y={45} len={11} limb={legL} foot motion={motion} />
        <Stick x={37} y={45} len={11} limb={legR} foot delay={0.3} motion={motion} />
        <Stick x={12.5} y={37} len={12} limb={armL} motion={motion} />
        {behind}
        <path d={CLOUD} fill="#fff" {...line} />
        <g transform={eyes ? `translate(${eyes.x} ${eyes.y})` : undefined}>
          {motion && shiftyEyes && (
            <animateTransform attributeName="transform" type="translate" values="-1 0;1 0;-1 0" dur="2s" repeatCount="indefinite" />
          )}
          <circle cx={26.5} cy={36} r={1.8} fill={INK} />
          <circle cx={35.5} cy={36} r={1.8} fill={INK} />
        </g>
        <path d={MOUTHS[mouth]} fill={mouth === 'o' ? INK : 'none'} {...line} strokeWidth={1.8} />
        <circle cx={22.5} cy={39} r={2} fill="#FFB4A8" />
        <circle cx={39.5} cy={39} r={2} fill="#FFB4A8" />
        <Stick x={51.5} y={36} len={12} limb={armR} motion={motion} />
        {front}
      </g>
    </g>
  )
}
