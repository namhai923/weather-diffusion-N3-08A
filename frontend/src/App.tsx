import { useEffect, useState } from 'react'
import { DEFAULT_WEATHER, generate, parseBoxes, type SourceTimeOfDay, type Weather } from './api'
import './App.css'

type NumericKey = { [K in keyof Weather]: Weather[K] extends number ? K : never }[keyof Weather]
type Slider = { key: NumericKey; label: string; min: number; max: number }

const SOURCE_TIMES: { value: SourceTimeOfDay; label: string }[] = [
  { value: 'daytime', label: 'Daytime' },
  { value: 'dawn/dusk', label: 'Dawn / dusk' },
  { value: 'night', label: 'Night (experimental)' },
  { value: 'auto', label: 'Auto-detect (experimental)' },
]

// Same names and ranges as CARLA WeatherParameters (snow is the generator's extra slider)
const SLIDERS: Slider[] = [
  { key: 'cloudiness', label: 'Cloudiness', min: 0, max: 100 },
  { key: 'precipitation', label: 'Precipitation', min: 0, max: 100 },
  { key: 'fog_density', label: 'Fog density', min: 0, max: 100 },
  { key: 'wetness', label: 'Wetness', min: 0, max: 100 },
  { key: 'snow', label: 'Snow', min: 0, max: 100 },
  { key: 'sun_altitude_angle', label: 'Sun altitude (°)', min: -90, max: 90 },
  // Azimuth only drives the preview's sun shading; diffusion ignores it.
  { key: 'sun_azimuth_angle', label: 'Sun azimuth (°, preview only)', min: 0, max: 360 },
]

export default function App() {
  const [file, setFile] = useState<File | null>(null)
  const [preview, setPreview] = useState<string | null>(null)
  const [weather, setWeather] = useState<Weather>(DEFAULT_WEATHER)
  const [useDiffusion, setUseDiffusion] = useState(false)
  const [boxesText, setBoxesText] = useState('')
  const [result, setResult] = useState<string | null>(null)
  const [meta, setMeta] = useState<Record<string, unknown> | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [busy, setBusy] = useState(false)

  // revoke the last preview URL on unmount
  useEffect(() => () => void (preview && URL.revokeObjectURL(preview)), [preview])

  function onFile(f: File | null) {
    setFile(f)
    setResult(null)
    setMeta(null)
    setPreview(f ? URL.createObjectURL(f) : null)
  }

  async function onGenerate() {
    if (!file) return
    setBusy(true)
    setError(null)
    try {
      const boxes = parseBoxes(boxesText)
      const r = await generate(file, weather, { useDiffusion, boxes })
      setResult(`data:image/jpeg;base64,${r.image}`)
      setMeta(r.meta)
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e))
    } finally {
      setBusy(false)
    }
  }

  return (
    <main className="app">
      <h1>Weather Diffusion</h1>
      <p className="sub">Change the weather of a driving image while keeping its labels valid.</p>

      <section className="controls">
        <label className="file">
          Image
          <input
            type="file"
            accept="image/*"
            onChange={(e) => onFile(e.target.files?.[0] ?? null)}
          />
        </label>

        {SLIDERS.map((s) => (
          <label key={s.key} className="slider">
            <span>
              {s.label}: <b>{weather[s.key]}</b>
            </span>
            <input
              type="range"
              aria-label={s.label}
              min={s.min}
              max={s.max}
              value={weather[s.key]}
              onChange={(e) => setWeather({ ...weather, [s.key]: Number(e.target.value) })}
            />
          </label>
        ))}

        <label className="slider">
          <span>Source photo taken at</span>
          <select
            aria-label="Source time of day"
            value={weather.source_timeofday}
            onChange={(e) =>
              setWeather({ ...weather, source_timeofday: e.target.value as SourceTimeOfDay })
            }
          >
            {SOURCE_TIMES.map((t) => (
              <option key={t.value} value={t.value}>
                {t.label}
              </option>
            ))}
          </select>
        </label>

        <label className="slider">
          <span>Seed</span>
          <input
            type="number"
            aria-label="Seed"
            min={0}
            value={weather.seed}
            onChange={(e) => setWeather({ ...weather, seed: Number(e.target.value) })}
          />
        </label>

        <label className="slider">
          <span>Label boxes to protect (optional, JSON)</span>
          <textarea
            aria-label="Boxes"
            rows={2}
            placeholder="[[x1, y1, x2, y2], ...]"
            value={boxesText}
            onChange={(e) => setBoxesText(e.target.value)}
          />
        </label>

        <label className="check">
          <input
            type="checkbox"
            checked={useDiffusion}
            onChange={(e) => setUseDiffusion(e.target.checked)}
          />
          Use diffusion (needs GPU backend; off = fast physics-only preview)
        </label>

        <div className="actions">
          <button onClick={onGenerate} disabled={!file || busy}>
            {busy ? 'Generating…' : 'Generate'}
          </button>
          <button className="secondary" onClick={() => setWeather(DEFAULT_WEATHER)}>
            Reset
          </button>
        </div>
        {error && (
          <p role="alert" className="error">
            {error}
          </p>
        )}
      </section>

      <section className="images">
        <figure>
          <figcaption>Original</figcaption>
          {preview ? <img src={preview} alt="original" /> : <div className="empty">No image</div>}
        </figure>
        <figure>
          <figcaption>Generated</figcaption>
          {result ? <img src={result} alt="generated" /> : <div className="empty">Not yet</div>}
        </figure>
      </section>

      {meta && (
        <details className="meta">
          <summary>Metadata</summary>
          <pre>{JSON.stringify(meta, null, 2)}</pre>
        </details>
      )}
    </main>
  )
}
