// The hero's drawn street: Hanoi's train street (1280 x 720, like a BDD frame), its weathers,
// the camera that draws it, its labeled objects and the two motorbikes that ride through it.
// The street is built in metres (x across, y up, z ahead) and seen from the track at eye
// height, so everything shrinks toward the far end, where the rails meet.
export type SceneWeather = 'clear' | 'rain' | 'fog' | 'snow' | 'night'

export type Pt = [number, number]

const FOCAL = 520 // px
const VANISH: Pt = [640, 372] // where the rails meet
const EYE = 1.6 // m, the camera's height

const round = (n: number, places = 1) => Math.round(n * 10 ** places) / 10 ** places

// a point of the street on the picture
export const at = (x: number, y: number, z: number): Pt => [VANISH[0] + (FOCAL * x) / z, VANISH[1] + (FOCAL * (EYE - y)) / z]
// how many px a metre takes at depth z
export const pxPerMetre = (z: number) => FOCAL / z
// an SVG points list
export const points = (pts: Pt[]) => pts.map(([x, y]) => `${round(x)},${round(y)}`).join(' ')
// a thing drawn in metres (origin on the ground, up is -y) stood at (x, z)
export function place(x: number, z: number) {
  const [px, py] = at(x, 0, z)
  return `translate(${round(px)} ${round(py)}) scale(${round(pxPerMetre(z), 3)})`
}

// Where the things that stand still stand, and their label boxes (metres, around the origin)
type Box = { x: number; y: number; w: number; h: number }
export const SPOTS = {
  train: { x: 0, z: 36, box: { x: -1.42, y: -3.92, w: 2.84, h: 3.9 } },
  sign: { x: 3.05, z: 10.5, box: { x: -0.44, y: -3.1, w: 0.88, h: 0.8 } },
  vendor: { x: 2.6, z: 6.6, box: { x: -0.76, y: -1.82, w: 1.52, h: 1.82 } },
  sitter: { x: -2.6, z: 5.4, box: { x: -0.2, y: -1.12, w: 0.62, h: 1.12 } },
} satisfies Record<string, { x: number; z: number; box: Box }>

// The label boxes of what stands still, on the picture
export const LABEL_BOXES = (['train', 'sign', 'vendor', 'sitter'] as const).map((key) => {
  const { x, z, box } = SPOTS[key]
  const [left, top] = at(x + box.x, -box.y, z)
  const s = pxPerMetre(z)
  return { name: key, x: round(left), y: round(top), w: round(box.w * s), h: round(box.h * s) }
})

// The motorbikes: one rides at the camera on the left of the track, one rides away on the
// right. Each rides at a steady speed from `from` to `to` (metres ahead) and starts over;
// with reduced motion it waits at `rest`. Its CSS class is its id.
export type Mover = { id: string; x: number; from: number; to: number; rest: number; seconds: number }
export const MOVERS: Mover[] = [
  { id: 'lp-moto-in', x: -1.35, from: 30, to: 1.3, rest: 8, seconds: 9 },
  { id: 'lp-moto-out', x: 1.35, from: 1.3, to: 30, rest: 11.5, seconds: 11 },
]
// a motorbike's label box, in metres around its front wheel
export const MOVER_BOX: Box = { x: -0.46, y: -1.88, w: 0.92, h: 1.88 }

// The keyframes: CSS moves a picture in straight lines, so the ride is cut in short stretches
// that follow the perspective. A bike fades in at the far end and out when it gets there.
const FRAMES = 24
export const MOVER_CSS =
  MOVERS.map((m) => {
    const frames = Array.from({ length: FRAMES + 1 }, (_, i) => {
      const z = m.from + ((m.to - m.from) * i) / FRAMES
      const [x, y] = at(m.x, 0, z)
      const far = m.from > m.to ? i : FRAMES - i // steps from the far end
      return `${round((i * 100) / FRAMES, 2)}%{transform:translate(${round(x)}px,${round(y)}px) scale(${round(pxPerMetre(z), 3)});opacity:${round(Math.min(1, far / 3), 2)}}`
    }).join('')
    return `@keyframes ${m.id}{${frames}}`
  }).join('') +
  `@media (prefers-reduced-motion:no-preference){${MOVERS.map((m) => `.${m.id}{animation:${m.id} ${m.seconds}s linear infinite}`).join('')}}`
