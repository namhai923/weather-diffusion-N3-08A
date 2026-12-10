import { useState, type CSSProperties } from 'react'
import { prefersMotion } from './prefersMotion'
import './motion.css'

const COLOURS = ['#FFD666', '#3B82F6', '#8A86A6', '#DB7810', '#22C55E']

// A small burst of sun, rain, fog, orange and green bits from the middle of its parent (which is
// positioned). Plays once on mount; nothing without motion.
export function Confetti({ pieces = 18 }: { pieces?: number }) {
  const [bits] = useState(() =>
    Array.from({ length: pieces }, (_, k) => {
      const a = (k / pieces) * Math.PI * 2
      return {
        '--x': `${Math.cos(a) * (50 + Math.random() * 40)}px`,
        '--y': `${Math.sin(a) * (36 + Math.random() * 30)}px`,
        '--r': `${Math.random() * 360}deg`,
        background: COLOURS[k % COLOURS.length],
        borderRadius: k % 3 === 0 ? '50%' : '2px',
      } as CSSProperties
    }),
  )
  if (!prefersMotion()) return null
  return (
    <span className="confetti" aria-hidden="true">
      {bits.map((style, k) => (
        <i key={k} style={style} />
      ))}
    </span>
  )
}

// Bits that fall over the whole parent (which is positioned): a batch is done. Plays once on
// mount; nothing without motion.
export function ConfettiFall({ pieces = 34 }: { pieces?: number }) {
  const [bits] = useState(() =>
    Array.from({ length: pieces }, (_, k) => {
      return {
        left: `${Math.random() * 100}%`,
        animationDelay: `${Math.random() * 0.5}s`,
        '--x': `${Math.random() * 80 - 40}px`,
        background: COLOURS[k % COLOURS.length],
      } as CSSProperties
    }),
  )
  if (!prefersMotion()) return null
  return (
    <span className="confetti-fall" aria-hidden="true">
      {bits.map((style, k) => (
        <i key={k} style={style} />
      ))}
    </span>
  )
}
