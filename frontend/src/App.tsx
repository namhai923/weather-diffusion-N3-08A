import { useEffect, useState } from 'react'
import { DEFAULT_WEATHER, generate, type Weather } from './api'
import './App.css'

type Slider = { key: keyof Weather; label: string; min: number; max: number }

// Same names and ranges as CARLA WeatherParameters
const SLIDERS: Slider[] = [
  { key: 'cloudiness', label: 'Cloudiness', min: 0, max: 100 },
  { key: 'precipitation', label: 'Precipitation', min: 0, max: 100 },
  { key: 'fog_density', label: 'Fog density', min: 0, max: 100 },
  { key: 'wetness', label: 'Wetness', min: 0, max: 100 },
  { key: 'sun_altitude_angle', label: 'Sun altitude (°)', min: -90, max: 90 },
  { key: 'sun_azimuth_angle', label: 'Sun azimuth (°)', min: 0, max: 360 },
]

export default function App() {
  const [file, setFile] = useState<File | null>(null)
  const [preview, setPreview] = useState<string | null>(null)
  const [weather, setWeather] = useState<Weather>(DEFAULT_WEATHER)
  const [useDiffusion, setUseDiffusion] = useState(false)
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
      const r = await generate(file, weather, useDiffusion)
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
          <span>Seed</span>
          <input
            type="number"
            aria-label="Seed"
            min={0}
            value={weather.seed}
            onChange={(e) => setWeather({ ...weather, seed: Number(e.target.value) })}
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
