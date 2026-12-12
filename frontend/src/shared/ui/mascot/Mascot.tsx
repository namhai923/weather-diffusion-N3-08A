import { useEffect, useRef, type Ref } from 'react'
import { useTranslation } from 'react-i18next'
import { prefersMotion } from '../motion/prefersMotion'
import './Mascot.css'

const INK = '#1F1F1F'
const CLOUD = 'M14 46h34a11 11 0 0 0 0-22 15 15 0 0 0-29 4 9 9 0 0 0-5 18z'

const SMILE = 'M28.4 39.6q2.6 2.4 5.2 0'
const GRIN = 'M27 41q4 5 8 0' // wider, for files held over a drop zone

// in a toast: how it went
const MOUTH = { done: GRIN, info: SMILE, warn: 'M28 40.6h6', error: 'M27.6 41.6q3.4-3.4 6.8 0' } as const
export type MascotMood = keyof typeof MOUTH

// The cloud's face; the eyes blink now and then. `look` is the group the watching mascot moves.
function Face({ lookRef, mouth = SMILE }: { lookRef?: Ref<SVGGElement>; mouth?: string }) {
  return (
    <>
      <g className="mascot-eyes">
        <g ref={lookRef}>
          <circle cx={26.5} cy={36} r={1.8} fill={INK} />
          <circle cx={35.5} cy={36} r={1.8} fill={INK} />
        </g>
      </g>
      <path className="mascot-mouth" d={mouth} fill="none" stroke={INK} strokeWidth={1.8} strokeLinecap="round" />
      <circle cx={22.5} cy={39} r={2} fill="#FFB4A8" />
      <circle cx={39.5} cy={39} r={2} fill="#FFB4A8" />
    </>
  )
}

// The clipboard the mascot holds (its empty list) and the pencil that taps at it.
function Clipboard() {
  const line = { stroke: INK, strokeLinecap: 'round', strokeLinejoin: 'round' } as const
  return (
    <>
      <g transform="rotate(7 58 42)">
        <rect x={46} y={25} width={25} height={33} rx={3.5} fill="#FFD9AE" {...line} strokeWidth={2.5} />
        <rect x={49.3} y={30} width={18.4} height={24.6} rx={1.5} fill="#FFFFFF" />
        <rect x={53.5} y={22} width={10} height={6} rx={2.2} fill="#F0953A" {...line} strokeWidth={2} />
        {[33.4, 40.2, 47].map((y) => (
          <rect key={y} x={51.8} y={y} width={3.6} height={3.6} rx={0.9} fill="none" {...line} strokeWidth={1.5} />
        ))}
        <path d="M58.5 35.2h6M58.5 42h6M58.5 48.8h4" {...line} stroke="#C9C9CF" strokeWidth={1.6} />
      </g>
      <circle cx={46.5} cy={46} r={3.6} fill="#FFFFFF" stroke={INK} strokeWidth={2.2} />
      <g className="mascot-pencil">
        <g transform="rotate(38 78 16)" {...line} strokeWidth={2}>
          <path d="M75.5 2h5v19l-2.5 5-2.5-5z" fill="#FFD565" />
          <path d="M75.5 2h5v4h-5z" fill="#FFB4A8" />
        </g>
      </g>
    </>
  )
}

// The label box around the mascot (the labels box): it draws itself, then its tag and corners pop on.
function LabelBox() {
  const { t } = useTranslation()
  return (
    <>
      <rect className="mascot-box" x={-4} y={5} width={70} height={48} pathLength={100} fill="none" stroke="#F0953A" strokeWidth={2.4} />
      <g className="mascot-box-tag">
        <path d="M-5.2 5v-10a2.5 2.5 0 0 1 2.5-2.5H22a2.5 2.5 0 0 1 2.5 2.5V5z" fill="#F0953A" />
        <text x={9.6} y={1.6} fontSize={8.6} fontWeight={700} fill={INK} textAnchor="middle">
          {t('common.mascotTag')}
        </text>
      </g>
      {[
        [66, 5],
        [66, 53],
        [-4, 53],
      ].map(([x, y], k) => (
        <rect
          key={k}
          className="mascot-box-corner"
          style={{ animationDelay: `${k * 0.1}s` }}
          x={x - 2.6}
          y={y - 2.6}
          width={5.2}
          height={5.2}
          rx={1}
          fill="#FFFFFF"
          stroke={INK}
          strokeWidth={1.8}
        />
      ))}
    </>
  )
}

// The cloud mascot: empty states, drop zones. It blinks; with `watch` its eyes follow the pointer;
// with `grin` it smiles wider (files held over it); `mood` gives it another mouth (toasts).
// With `clipboard` it holds one (nothing to review): `size` is then the width of both.
// With `labeled` it sits in a label box of its own (the labels box), `size` again the whole width.
export function Mascot({
  size = 64,
  watch = false,
  grin = false,
  mood = grin ? 'done' : 'info',
  clipboard = false,
  labeled = false,
}: {
  size?: number
  watch?: boolean
  grin?: boolean
  mood?: MascotMood
  clipboard?: boolean
  labeled?: boolean
}) {
  const svg = useRef<SVGSVGElement>(null)
  const look = useRef<SVGGElement>(null)
  const box = clipboard ? [2, 2, 92, 62] : labeled ? [-8, -8, 78, 65] : [0, 0, 64, 52]
  useEffect(() => {
    if (!watch || !prefersMotion()) return
    const onMove = (e: PointerEvent) => {
      const r = svg.current?.getBoundingClientRect()
      if (!r || !look.current) return
      // from the face: the clipboard makes the picture wider
      const dx = e.clientX - (r.left + r.width * (clipboard ? 0.32 : 0.5))
      const dy = e.clientY - (r.top + r.height * (clipboard ? 0.58 : 0.7))
      const d = Math.hypot(dx, dy) || 1
      look.current.setAttribute('transform', `translate(${((dx / d) * 1.6).toFixed(2)} ${((dy / d) * 1.2).toFixed(2)})`)
    }
    window.addEventListener('pointermove', onMove)
    return () => window.removeEventListener('pointermove', onMove)
  }, [watch, clipboard])
  return (
    <svg
      ref={svg}
      className="mascot"
      width={size}
      height={(size * box[3]) / box[2]}
      viewBox={box.join(' ')}
      overflow={clipboard || labeled ? 'visible' : undefined}
      aria-hidden="true"
    >
      <path d={CLOUD} fill="#FFFFFF" stroke={INK} strokeWidth={2.5} strokeLinejoin="round" />
      <Face lookRef={look} mouth={MOUTH[mood]} />
      {clipboard && <Clipboard />}
      {labeled && <LabelBox />}
    </svg>
  )
}

const outline = { stroke: INK, strokeWidth: 2.5, strokeLinejoin: 'round', strokeLinecap: 'round' } as const

// The loading mascot (spinner board, variant E): the cloud bobs while the weather around it
// changes, sun, rain, snow, moon, one per 1.6 s. With reduced motion it holds still.
export function MascotLoader({ size = 150 }: { size?: number }) {
  return (
    <div className="mascot-loader" style={{ width: size, height: size }} aria-hidden="true">
      <svg viewBox="0 0 150 150">
        <g className="loader-acc">
          <g transform="translate(88 6)">
            <path d="M22 0v6M22 38v6M0 22h6M38 22h6M6.4 6.4l4 4M33.6 33.6l4 4M37.6 6.4l-4 4M10.4 33.6l-4 4" fill="none" {...outline} />
            <circle cx={22} cy={22} r={11} fill="#FFD666" {...outline} />
          </g>
        </g>
        <g className="loader-acc">
          <g transform="translate(30 98)" fill="none" stroke="#3B82F6" strokeWidth={5} strokeLinecap="round">
            <path d="M14 0l-4 12" />
            <path d="M38 8l-4 12" />
            <path d="M62 0l-4 12" />
            <path d="M86 8l-4 12" />
          </g>
        </g>
        <g className="loader-acc">
          <g transform="scale(1.6)" fill="none" stroke={INK} strokeWidth={2} strokeLinecap="round">
            <path transform="translate(25 68)" d="M0 -4v8M-3.5 -2l7 4M-3.5 2l7 -4" />
            <path transform="translate(45 76)" d="M0 -4v8M-3.5 -2l7 4M-3.5 2l7 -4" />
            <path transform="translate(65 68)" d="M0 -4v8M-3.5 -2l7 4M-3.5 2l7 -4" />
          </g>
        </g>
        <g className="loader-acc">
          <path transform="translate(92 4)" d="M24 2a20 20 0 1 0 16 28A16 16 0 0 1 24 2z" fill="#FFD666" {...outline} />
          <path d="M22 20l1.5 3.5 3.5 1.5-3.5 1.5-1.5 3.5-1.5-3.5-3.5-1.5 3.5-1.5z" fill="#FFFFFF" stroke={INK} strokeWidth={1.8} strokeLinejoin="round" />
        </g>
        <g className="loader-cloud">
          <svg x={15} y={22} width={120} height={96} viewBox="0 0 64 52">
            <path d={CLOUD} fill="#FFFFFF" {...outline} />
            <Face />
          </svg>
        </g>
      </svg>
    </div>
  )
}

// The mascot asleep (a paused batch): closed eyes, slow breathing, z's drifting up.
export function MascotAsleep({ size = 84 }: { size?: number }) {
  return (
    <svg className="mascot-asleep" width={size} height={(size * 62) / 80} viewBox="-4 -8 80 62" aria-hidden="true">
      <g className="mascot-breath">
        <path d={CLOUD} fill="#FFFFFF" {...outline} />
        <path d="M24 36q2.5 2 5 0M33 36q2.5 2 5 0M29 41h4" fill="none" stroke={INK} strokeWidth={1.8} strokeLinecap="round" />
        <circle cx={22.5} cy={39} r={2} fill="#FFB4A8" />
        <circle cx={39.5} cy={39} r={2} fill="#FFB4A8" />
      </g>
      <g fill={INK} fontWeight={700}>
        <text className="mascot-z" x={54} y={14} fontSize={14}>
          z
        </text>
        <text className="mascot-z" x={62} y={6} fontSize={18}>
          Z
        </text>
      </g>
    </svg>
  )
}

const SMALL_CLOUD = 'M10 36h36a10 10 0 0 0 0-20 14 14 0 0 0-27 3 8 8 0 0 0-9 17z'

// Two faint clouds drifting across an empty frame (its parent is positioned and clips them).
export function DriftingClouds() {
  return (
    <span className="drift-clouds" aria-hidden="true">
      <svg width={60} height={38} viewBox="0 0 64 40">
        <path d={SMALL_CLOUD} fill="#FFFFFF" stroke="#C9C9CF" strokeWidth={2} />
      </svg>
      <svg width={44} height={28} viewBox="0 0 64 40">
        <path d={SMALL_CLOUD} fill="#FFFFFF" stroke="#C9C9CF" strokeWidth={2} />
      </svg>
    </span>
  )
}
