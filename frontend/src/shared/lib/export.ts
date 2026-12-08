// What the batch zip and the review zip share: how a generated image is named, the label
// check columns of their CSV files, and the zip itself. Each export adds only its own columns.
import { strToU8, zipSync } from 'fflate'
import type { GenerateResult } from '../api/client'

// File name without its extension: the key BDD label files use ("b1c66a42-6f7d68ca.jpg").
export const stem = (name: string) => name.replace(/\.[^./\\]+$/, '')

// One name for one generated image in every export and download: {stem}_{weather id}_s{seed},
// e.g. "b1c66a42-6f7d68ca_rain_night_s42".
export const outputName = (sourceName: string, weatherId: string, seed: number) =>
  `${stem(sourceName)}_${weatherId}_s${seed}`

// The label check's columns, the same in results.csv (batch) and decisions.csv (review).
export const CHECK_COLUMNS = [
  'kept',
  'baseline',
  'kept_rate',
  'large_lost',
  'invented',
  'weather_agreement',
  'layout_ssim',
  'label_source',
  'source_timeofday',
  'source_weather',
  'reasons',
] as const
export type CheckColumn = (typeof CHECK_COLUMNS)[number]

// The check columns of one image. failure: why there is no result (a failed generation).
export function checkCells(result: GenerateResult | null | undefined, failure?: string | null): Record<CheckColumn, unknown> {
  const v = result?.verification
  return {
    kept: v?.kept,
    baseline: v?.baseline,
    kept_rate: v?.kept_rate,
    large_lost: v?.large_lost,
    invented: v?.invented,
    weather_agreement: v?.weather_agreement,
    layout_ssim: v?.layout_ssim,
    label_source: v?.label_source,
    source_timeofday: result?.source?.timeofday,
    source_weather: result?.source?.weather,
    reasons: v ? v.reasons.join('; ') : (failure ?? result?.verification_error),
  }
}

const csvCell = (v: unknown) => {
  const text = v === null || v === undefined ? '' : String(v)
  return /[",\n]/.test(text) ? `"${text.replace(/"/g, '""')}"` : text
}

// A CSV file: a header row, then one row per record (empty cell for null / undefined).
export function toCsv<C extends string>(columns: readonly C[], rows: Record<C, unknown>[]): string {
  const lines = rows.map((row) => columns.map((c) => csvCell(row[c])).join(','))
  return [columns.join(','), ...lines].join('\n') + '\n'
}

const base64Bytes = (b64: string) => Uint8Array.from(atob(b64), (c) => c.charCodeAt(0))

export type ZipEntry = string | { jpegBase64: string }

// A zip of text files and base64 JPEGs (stored: JPEGs do not compress further).
export function zip(entries: Record<string, ZipEntry>): Uint8Array {
  const files: Record<string, Uint8Array> = {}
  for (const [path, e] of Object.entries(entries)) files[path] = typeof e === 'string' ? strToU8(e) : base64Bytes(e.jpegBase64)
  return zipSync(files, { level: 0 })
}
