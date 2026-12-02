// Client for the weather generation API (backend/app/main.py).

export type Weather = {
  cloudiness: number
  precipitation: number
  fog_density: number
  wetness: number
  sun_altitude_angle: number
  sun_azimuth_angle: number
  seed: number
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
  sun_altitude_angle: 45,
  sun_azimuth_angle: 0,
  seed: 42,
}

export const API_URL: string = import.meta.env.VITE_API_URL ?? 'http://localhost:8000'

export async function generate(
  image: File,
  weather: Weather,
  useDiffusion: boolean,
  baseUrl: string = API_URL,
): Promise<GenerateResult> {
  const form = new FormData()
  form.append('image', image)
  for (const [k, v] of Object.entries(weather)) form.append(k, String(v))
  form.append('use_diffusion', String(useDiffusion))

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
