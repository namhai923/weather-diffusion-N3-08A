import { useId, type ReactNode } from 'react'
import { useTranslation } from 'react-i18next'
import { INK, line } from './drawing'
import { StickCloud } from './StickCloud'

// "Don't … / Instead of … / … / That's the point!": three pairs of a problem, two drawn scenes
// and the answer, as a comic strip. Each scene is a round drawing with the stick mascot.

const BLUE = '#3B82F6'

const rays = (cx: number, cy: number, r: number) =>
  Array.from({ length: 10 }, (_, i) => {
    const t = (i * Math.PI) / 5
    return `M${cx + Math.cos(t) * r} ${cy + Math.sin(t) * r}L${cx + Math.cos(t) * (r + 16)} ${cy + Math.sin(t) * (r + 16)}`
  }).join('')

function RainLines({ x, y, w, h, n }: { x: number; y: number; w: number; h: number; n: number }) {
  return Array.from({ length: n }, (_, i) => (
    <path
      key={i}
      className="lp-fall"
      style={{ animationDelay: `-${(i * 0.37) % 1}s` }}
      d={`M${x + (i * w) / n + (i % 2) * 6} ${y + ((i * 13) % h)}l-3 9`}
      {...line}
      stroke={BLUE}
      strokeWidth={2}
    />
  ))
}

// a little street photo: sky, road, two buildings, a car
function Photo({ x, y, w, h, wet }: { x: number; y: number; w: number; h: number; wet?: boolean }) {
  return (
    <g>
      <rect x={x} y={y} width={w} height={h} rx={6} fill={wet ? '#5b6b86' : '#9ccbf0'} {...line} />
      <path
        d={`M${x} ${y + h * 0.62}L${x + w * 0.42} ${y + h * 0.45}h${w * 0.16}L${x + w} ${y + h * 0.62}V${y + h - 6}a6 6 0 0 1-6 6H${x + 6}a6 6 0 0 1-6-6z`}
        fill={wet ? '#3c465a' : '#8a8f99'}
        {...line}
      />
      <rect x={x + w * 0.2} y={y + h * 0.2} width={w * 0.14} height={h * 0.3} fill={wet ? '#7b6e7a' : '#d98b6a'} {...line} strokeWidth={1.8} />
      <rect x={x + w * 0.66} y={y + h * 0.14} width={w * 0.16} height={h * 0.36} fill={wet ? '#7a7f90' : '#e8d8b8'} {...line} strokeWidth={1.8} />
      <rect x={x + w * 0.4} y={y + h * 0.5} width={w * 0.2} height={h * 0.16} rx={3} fill="#2b2b2b" {...line} strokeWidth={1.8} />
    </g>
  )
}

const Box = ({ x, y, w, h }: { x: number; y: number; w: number; h: number }) => (
  <rect x={x} y={y} width={w} height={h} fill="none" stroke="#16a34a" strokeWidth={3} rx={1} />
)

const Drip = ({ x, y }: { x: number; y: number }) => (
  <path className="lp-drip" d={`M${x} ${y}q-6 10 0 14q6-4 0-14z`} fill="#9CCBF0" {...line} strokeWidth={2} />
)

const Spark = ({ d, delay }: { d: string; delay?: string }) => (
  <path className="lp-spark" style={delay ? { animationDelay: delay } : undefined} d={d} fill="#fff" {...line} strokeWidth={2} />
)

// words: the few drawn words a scene shows, translated by the caller at render
type Scene = { bg: string; draw: (motion: boolean, words: { keep: string }) => ReactNode }

const SCENES = {
  // waiting in the sun for rain that never comes
  wait: {
    bg: '#FFD565',
    draw: (m) => (
      <>
        <g className="lp-sun">
          <circle cx={300} cy={110} r={34} fill="#FFF2D0" {...line} />
          <path d={rays(300, 110, 44)} fill="none" {...line} />
        </g>
        <path d="M0 300h400v100H0z" fill="#FFDCB6" {...line} />
        <path d="M150 300l-40 100M250 300l40 100" fill="none" {...line} />
        <g>
          <path d="M92 300l18-70 18 70M110 230v70" fill="none" {...line} />
          <rect x={84} y={196} width={52} height={36} rx={6} fill="#fff" {...line} />
          <circle cx={110} cy={214} r={11} fill={INK} />
          <circle cx={106} cy={210} r={3} fill="#fff" />
        </g>
        <StickCloud x={170} y={110} s={3.1} mouth="flat" armL={[150]} armR={[-25]} legR={[-6, '-6;-18;-6', 0.6]} motion={m} />
        <Drip x={262} y={150} />
      </>
    ),
  },
  // the same photo, raining, on a tablet
  rain: {
    bg: '#FFDCB6',
    draw: (m) => (
      <>
        <StickCloud x={120} y={70} s={3.2} mouth="grin" bob={4} armL={[-40]} armR={[40]} motion={m} />
        <g transform="rotate(-6 210 260)">
          <rect x={140} y={200} width={150} height={104} rx={8} fill={INK} {...line} />
          <Photo x={150} y={210} w={130} h={84} wet />
          <RainLines x={152} y={212} w={126} h={76} n={14} />
        </g>
        <path d="M110 330h220" {...line} />
      </>
    ),
  },
  // drawing every box again by hand
  redraw: {
    bg: '#FEF8C4',
    draw: (m) => (
      <>
        <g className="lp-wobble">
          {[0, 1, 2, 3, 4, 5, 6].map((i) => (
            <rect key={i} x={44 + (i % 2) * 6} y={250 - i * 22} width={100} height={20} rx={3} fill="#fff" {...line} />
          ))}
        </g>
        <path d="M30 300h340" {...line} />
        <path d="M60 300v80M340 300v80" {...line} />
        <StickCloud x={150} y={120} s={2.6} mouth="sad" armL={[30]} armR={[-70, '-70;-50;-70', 0.5]} motion={m} />
        <Photo x={262} y={236} w={100} h={64} />
        <rect className="lp-drawbox" x={296} y={266} width={24} height={18} fill="none" stroke="#0EA5E9" strokeWidth={3} strokeDasharray="4 3" />
        <Drip x={300} y={140} />
      </>
    ),
  },
  // the labels just stay
  keep: {
    bg: '#FFD565',
    draw: (m) => (
      <>
        <g className="lp-tilt">
          <rect x={104} y={96} width={190} height={130} rx={10} fill="#fff" {...line} />
          <Photo x={116} y={108} w={166} h={106} wet />
          <Box x={170} y={156} w={36} h={26} />
          <Box x={228} y={148} w={24} h={30} />
          <Box x={130} y={160} w={20} h={16} />
        </g>
        <StickCloud x={112} y={170} s={2.8} mouth="grin" armL={[150]} armR={[-150, '-150;-120;-150', 0.7]} motion={m} />
        <Spark d="M330 120l6 14 14 6-14 6-6 14-6-14-14-6 14-6z" />
        <Spark d="M70 110l4 9 9 4-9 4-4 9-4-9-9-4 9-4z" delay="-.6s" />
      </>
    ),
  },
  // hoping it worked
  hope: {
    bg: '#FFDCB6',
    draw: (m) => (
      <>
        <rect x={70} y={90} width={200} height={140} rx={10} fill="#fff" {...line} />
        <Photo x={82} y={102} w={176} h={116} wet />
        <path d="M110 230l-20 90M230 230l20 90" {...line} />
        <StickCloud x={200} y={150} s={2.9} mouth="o" armL={[40]} armR={[-40]} shiftyEyes motion={m} />
        <g className="lp-dice" transform="translate(300 300)">
          <rect x={-18} y={-18} width={36} height={36} rx={7} fill="#fff" {...line} />
          <circle cx={-7} cy={-7} r={3} fill={INK} />
          <circle cx={7} cy={7} r={3} fill={INK} />
          <circle cx={0} cy={0} r={3} fill={INK} />
        </g>
      </>
    ),
  },
  // checking each label with a lens, then Keep
  check: {
    bg: '#FEF8C4',
    draw: (m, words) => (
      <>
        <rect x={60} y={80} width={210} height={146} rx={10} fill="#fff" {...line} />
        <Photo x={72} y={92} w={186} h={122} wet />
        <Box x={130} y={148} w={40} h={30} />
        <Box x={196} y={140} w={28} h={34} />
        <Box x={86} y={154} w={22} h={18} />
        <g className="lp-lens" transform="translate(98 162)">
          <circle cx={0} cy={0} r={24} fill="#ffffff55" {...line} strokeWidth={3} />
          <path d="M17 17l18 18" {...line} strokeWidth={6} />
        </g>
        <StickCloud x={220} y={200} s={2.6} mouth="smile" armL={[120]} armR={[-30]} bob={2} motion={m} />
        <g className="lp-press">
          <rect x={96} y={290} width={120} height={50} rx={25} fill="#DB7810" {...line} />
          <text x={156} y={322} textAnchor="middle" fontFamily="Roboto, sans-serif" fontWeight={700} fontSize={20} fill="#fff">
            {words.keep}
          </text>
        </g>
      </>
    ),
  },
} satisfies Record<string, Scene>

type SceneName = keyof typeof SCENES

function Disc({ scene, motion }: { scene: SceneName; motion: boolean }) {
  const { t } = useTranslation()
  const clip = useId()
  return (
    <svg className="lp-disc" viewBox="0 0 400 400" aria-hidden="true">
      <defs>
        <clipPath id={clip}>
          <circle cx={200} cy={200} r={192} />
        </clipPath>
      </defs>
      <g clipPath={`url(#${clip})`}>
        <rect width={400} height={400} fill={SCENES[scene].bg} />
        {SCENES[scene].draw(motion, { keep: t('landing.story.keepButton') })}
      </g>
      <circle cx={200} cy={200} r={192} fill="none" {...line} strokeWidth={2} />
    </svg>
  )
}

function Panel({ scene, bubble, at, extra, motion }: { scene: SceneName; bubble: string; at: 'tl' | 'bl' | 'tr'; extra?: ReactNode; motion: boolean }) {
  return (
    <div className="lp-panel">
      <Disc scene={scene} motion={motion} />
      <span className={`lp-bubble ${at}`}>{bubble}</span>
      {extra}
    </div>
  )
}

function RainShout() {
  const { t } = useTranslation()
  return (
    <span className="lp-shout" style={{ right: 40, top: 36 }} aria-hidden="true">
      {t('landing.story.rainShout')}
      <svg viewBox="0 0 30 90">
        <path d="M15 0l-8 30h10l-10 30h10l-8 30" fill="none" stroke={INK} strokeWidth={2.5} strokeLinejoin="round" />
      </svg>
    </span>
  )
}
function PassShout() {
  const { t } = useTranslation()
  return (
    <span className="lp-shout pass" style={{ right: 44, bottom: 70 }} aria-hidden="true">
      {t('landing.story.passShout')}
    </span>
  )
}
const RAIN_SHOUT = <RainShout />
const PASS_SHOUT = <PassShout />

// the words are i18n keys, translated at render
type Pair = {
  no: string
  before: [SceneName, string, 'tl' | 'bl' | 'tr']
  after: [SceneName, string, 'tl' | 'bl' | 'tr', ReactNode?]
  yes: string
}

const PAIRS: Pair[] = [
  {
    no: 'landing.story.rain.no',
    before: ['wait', 'landing.story.rain.before', 'tl'],
    after: ['rain', 'landing.story.rain.after', 'bl', RAIN_SHOUT],
    yes: 'landing.story.rain.yes',
  },
  {
    no: 'landing.story.boxes.no',
    before: ['redraw', 'landing.story.boxes.before', 'tl'],
    after: ['keep', 'landing.story.boxes.after', 'bl'],
    yes: 'landing.story.boxes.yes',
  },
  {
    no: 'landing.story.check.no',
    before: ['hope', 'landing.story.check.before', 'tl'],
    after: ['check', 'landing.story.check.after', 'tr', PASS_SHOUT],
    yes: 'landing.story.check.yes',
  },
]

export function Story({ motion }: { motion: boolean }) {
  const { t } = useTranslation()
  return (
    <section className="lp-story" id="lp-why" aria-label={t('landing.story.label')}>
      {PAIRS.map((p) => (
        <div className="lp-pair" key={p.no}>
          <div className="lp-col">
            <p className="lp-say">{t(p.no)}</p>
            <Panel scene={p.before[0]} bubble={t(p.before[1])} at={p.before[2]} motion={motion} />
          </div>
          <div className="lp-col">
            <Panel scene={p.after[0]} bubble={t(p.after[1])} at={p.after[2]} extra={p.after[3]} motion={motion} />
            <p className="lp-say">{t(p.yes)}</p>
          </div>
        </div>
      ))}
    </section>
  )
}
