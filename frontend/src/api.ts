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

export type GenerateResult = {
  image: string // base64 JPEG
  meta: Record<string, unknown>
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

// Parse the box field: '' -> no boxes; otherwise JSON [[x1, y1, x2, y2], ...] in image pixels.
export function parseBoxes(text: string): Box[] {
  if (!text.trim()) return []
  let value: unknown
  try {
    value = JSON.parse(text)
  } catch {
    throw new Error('Boxes must be JSON, e.g. [[100, 200, 180, 260]]')
  }
  const ok =
    Array.isArray(value) &&
    value.every(
      (b) => Array.isArray(b) && b.length === 4 && b.every((v) => typeof v === 'number'),
    )
  if (!ok) throw new Error('Each box must be [x1, y1, x2, y2] (4 numbers)')
  const boxes = value as Box[]
  const bad = boxes.find(([x1, y1, x2, y2]) => x2 <= x1 || y2 <= y1)
  if (bad) throw new Error(`Box [${bad.join(', ')}] needs x2 > x1 and y2 > y1`)
  return boxes
}

export type GenerateOptions = {
  useDiffusion?: boolean // false: CPU physics-only preview
  boxes?: Box[] // label boxes to pin during diffusion
  baseUrl?: string // defaults to VITE_API_URL
}

export async function generate(
  image: File,
  weather: Weather,
  { useDiffusion = false, boxes = [], baseUrl = API_URL }: GenerateOptions = {},
): Promise<GenerateResult> {
  const form = new FormData()
  form.append('image', image)
  for (const [k, v] of Object.entries(weather)) form.append(k, String(v))
  form.append('use_diffusion', String(useDiffusion))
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
