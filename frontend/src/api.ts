// Client for the weather generation API (backend/app/main.py).

// Time of day of the uploaded photo; 'auto' lets the backend guess from brightness.
export type SourceTimeOfDay = 'daytime' | 'dawn/dusk' | 'night' | 'auto'

export type Weather = {
  cloudiness: number
  precipitation: number
  fog_density: number
  wetness: number
  snow: number
  sun_altitude_angle: number
  sun_azimuth_angle: number
  seed: number
  source_timeofday: SourceTimeOfDay
}

// One reference box of the label check (backend verify.check.ObjectResult)
export type CheckedObject = {
  index: number
  category: string
  box: Box
  size: 'small' | 'medium' | 'large'
  kept: boolean
  iou: number | null
}

// Label + weather check of the generated image (backend verify.service). The image is
// returned whatever the decision; the reviewer makes the final call.
export type Verification = {
  label_source: 'labels' | 'detector' // reference: the given labels, or detections on the original
  decision: 'pass' | 'review' | 'reject'
  reasons: string[] // why not pass (empty on pass)
  gt_boxes: number
  checkable: number
  baseline: number
  kept: number
  kept_rate: number | null
  large_lost: number
  invented: number
  layout_ssim: number
  weather_agreement: number | null
  weather_ok: boolean | null
  target_text: string | null
  objects: CheckedObject[]
  invented_objects: { box: Box; label: string; score: number }[]
}

export type GenerateResult = {
  image: string // base64 JPEG
  meta: Record<string, unknown>
  verification?: Verification | null
  verification_error?: string | null // why there is no verification
}

export const DEFAULT_WEATHER: Weather = {
  cloudiness: 0,
  precipitation: 0,
  fog_density: 0,
  wetness: 0,
  snow: 0,
  sun_altitude_angle: 45,
  sun_azimuth_angle: 0,
  seed: 42,
  source_timeofday: 'daytime',
}

export const API_URL: string = import.meta.env.VITE_API_URL ?? 'http://localhost:8000'

// Ground-truth box in source pixels: [x1, y1, x2, y2]. Boxes are pinned during diffusion.
export type Box = [number, number, number, number]
// A box with its BDD category ("car", "pedestrian", ...): the label check uses it.
export type LabeledBox = { box: Box; category?: string }

const isBox = (b: unknown): b is Box =>
  Array.isArray(b) && b.length === 4 && b.every((v) => typeof v === 'number')

const isLabeledBox = (b: unknown): b is LabeledBox =>
  typeof b === 'object' &&
  b !== null &&
  !Array.isArray(b) &&
  isBox((b as LabeledBox).box) &&
  ['string', 'undefined'].includes(typeof (b as LabeledBox).category)

// Parse the box field: '' -> no boxes; otherwise JSON in image pixels, each box
// [x1, y1, x2, y2] or {"box": [x1, y1, x2, y2], "category": "car"}.
export function parseBoxes(text: string): (Box | LabeledBox)[] {
  if (!text.trim()) return []
  let value: unknown
  try {
    value = JSON.parse(text)
  } catch {
    throw new Error('Boxes must be JSON, e.g. [[100, 200, 180, 260]]')
  }
  const ok = Array.isArray(value) && value.every((b) => isBox(b) || isLabeledBox(b))
  if (!ok)
    throw new Error(
      'Each box must be [x1, y1, x2, y2] (4 numbers) or {"box": [x1, y1, x2, y2], "category": "car"}',
    )
  const boxes = value as (Box | LabeledBox)[]
  const bad = boxes
    .map((b) => (isBox(b) ? b : b.box))
    .find(([x1, y1, x2, y2]) => x2 <= x1 || y2 <= y1)
  if (bad) throw new Error(`Box [${bad.join(', ')}] needs x2 > x1 and y2 > y1`)
  return boxes
}

export type GenerateOptions = {
  useDiffusion?: boolean // false: CPU physics-only preview
  verify?: boolean // request a check of the submitted labels
  boxes?: (Box | LabeledBox)[] // label boxes to pin during diffusion (and check, with a category)
  baseUrl?: string // defaults to VITE_API_URL
}

export async function generate(
  image: File,
  weather: Weather,
  { useDiffusion = false, verify = false, boxes = [], baseUrl = API_URL }: GenerateOptions = {},
): Promise<GenerateResult> {
  const form = new FormData()
  form.append('image', image)
  for (const [k, v] of Object.entries(weather)) form.append(k, String(v))
  form.append('use_diffusion', String(useDiffusion))
  form.append('verify', String(verify))
  if (boxes.length > 0) form.append('boxes', JSON.stringify(boxes))

  const res = await fetch(`${baseUrl}/api/generate`, { method: 'POST', body: form })
  if (!res.ok) {
    let detail = res.statusText
    try {
      const body = await res.json()
      detail = typeof body.detail === 'string' ? body.detail : JSON.stringify(body.detail)
    } catch {
      /* keep statusText */
    }
    throw new Error(`${res.status}: ${detail}`)
  }
  return res.json()
}
