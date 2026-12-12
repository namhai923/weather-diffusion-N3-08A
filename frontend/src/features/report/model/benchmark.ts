import type { Score } from './conditions'

// Run 1 (A–D, Kaggle T4, 44 images; A: 36): summary.csv of the D v2 benchmark.
export type MethodKey = 'A' | 'B' | 'C' | 'D'
export type MethodRun = {
  key: MethodKey
  images: number
  seconds: number
  perHour: number
  usefulPerHour: number
  kept: number
  weather: number
  reject: number
  kid: number
  vram: number
}

export const RUN_AD: MethodRun[] = [
  { key: 'A', images: 36, seconds: 6.1, perHour: 589, usefulPerHour: 49.1, kept: 46.7, weather: 86.1, reject: 77.8, kid: 1.27, vram: 4.57 },
  { key: 'B', images: 44, seconds: 18.1, perHour: 199, usefulPerHour: 36.2, kept: 54.2, weather: 93.2, reject: 68.2, kid: 1.2, vram: 4.1 },
  { key: 'C', images: 44, seconds: 16.1, perHour: 224, usefulPerHour: 35.6, kept: 58.6, weather: 68.2, reject: 63.6, kid: 0.89, vram: 6.13 },
  { key: 'D', images: 44, seconds: 16.8, perHour: 214, usefulPerHour: 82.7, kept: 66.5, weather: 97.7, reject: 50.0, kid: 0.95, vram: 5.97 },
]

export type AdMetric = 'usefulPerHour' | 'kept' | 'weather' | 'reject' | 'seconds' | 'kid' | 'vram'

// The button, label and note of each metric are in the translation files under report.metrics.ad.<id>.
export const AD_METRICS: { id: AdMetric; max: number; format: (v: number) => string }[] = [
  { id: 'usefulPerHour', max: 100, format: (v) => v.toFixed(1) },
  { id: 'kept', max: 100, format: (v) => `${v.toFixed(1)}%` },
  { id: 'weather', max: 100, format: (v) => `${v.toFixed(1)}%` },
  { id: 'reject', max: 100, format: (v) => `${v.toFixed(1)}%` },
  { id: 'seconds', max: 20, format: (v) => `${v.toFixed(1)} s` },
  { id: 'kid', max: 1.5, format: (v) => v.toFixed(2) },
  { id: 'vram', max: 8, format: (v) => `${v.toFixed(2)} GB` },
]

// Run 2 (D/E, 50 pairs, 12 conditions): per-condition metrics shown in the dumbbell chart.
export type ConditionMetric = keyof Score

// The button, label and note of each metric are in the translation files under report.metrics.condition.<id>.
export const CONDITION_METRICS: { id: ConditionMetric; percent: boolean; max: number }[] = [
  { id: 'independent', percent: true, max: 1 },
  { id: 'small', percent: true, max: 1 },
  { id: 'weather', percent: true, max: 1 },
  { id: 'kid', percent: false, max: 4000 },
]

export const formatScore = (v: number | null, percent: boolean) => (v == null ? '—' : percent ? `${Math.round(v * 100)}%` : `${Math.round(v)}`)

// Pass / Review / Reject over the 50 pairs
export const DECISIONS = {
  D: { pass: 9, review: 25, reject: 16 },
  E: { pass: 15, review: 30, reject: 5 },
} as const
