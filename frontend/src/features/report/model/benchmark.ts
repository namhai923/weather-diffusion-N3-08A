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

export const AD_METRICS: { id: AdMetric; button: string; label: string; note: string; max: number; format: (v: number) => string }[] = [
  { id: 'usefulPerHour', button: 'Ảnh dùng được/giờ', label: 'Ảnh dùng được mỗi giờ', note: 'Cao hơn tốt hơn · ảnh giữ ít nhất 70% vật thể', max: 100, format: (v) => v.toFixed(1) },
  { id: 'kept', button: 'Giữ vật thể', label: 'Giữ vật thể', note: 'Cao hơn tốt hơn · YOLO, trước lớp vật lý', max: 100, format: (v) => `${v.toFixed(1)}%` },
  { id: 'weather', button: 'Đúng thời tiết', label: 'Đúng thời tiết (CLIP)', note: 'Cao hơn tốt hơn · 6 điều kiện', max: 100, format: (v) => `${v.toFixed(1)}%` },
  { id: 'reject', button: 'Reject', label: 'Ảnh bị loại', note: 'Thấp hơn tốt hơn', max: 100, format: (v) => `${v.toFixed(1)}%` },
  { id: 'seconds', button: 'Thời gian/ảnh', label: 'Thời gian mỗi ảnh', note: 'Thấp hơn tốt hơn · Kaggle T4', max: 20, format: (v) => `${v.toFixed(1)} s` },
  { id: 'kid', button: 'KID', label: 'CLIP KID ×1000', note: 'Thấp hơn tốt hơn · khoảng cách tới ảnh BDD100K thật', max: 1.5, format: (v) => v.toFixed(2) },
  { id: 'vram', button: 'VRAM', label: 'VRAM đỉnh', note: 'Thấp hơn tốt hơn · T4 có 16 GB', max: 8, format: (v) => `${v.toFixed(2)} GB` },
]

// Run 2 (D/E, 50 pairs, 12 conditions): per-condition metrics shown in the dumbbell chart.
export type ConditionMetric = keyof Score

export const CONDITION_METRICS: { id: ConditionMetric; button: string; label: string; percent: boolean; note: string; max: number }[] = [
  { id: 'independent', button: 'Giữ vật thể', label: 'Giữ vật thể', percent: true, note: 'Cao hơn tốt hơn', max: 1 },
  { id: 'small', button: 'Vật thể nhỏ', label: 'Vật thể nhỏ', percent: true, note: 'Cao hơn tốt hơn', max: 1 },
  { id: 'weather', button: 'Đúng thời tiết', label: 'Đúng thời tiết (CLIP)', percent: true, note: 'Cao hơn tốt hơn · trời quang không có thời tiết đích', max: 1 },
  { id: 'kid', button: 'Gần ảnh thật (KID)', label: 'CLIP KID ×1000', percent: false, note: 'Thấp hơn tốt hơn · chỉ 9 điều kiện có ảnh tham chiếu', max: 4000 },
]

export const formatScore = (v: number | null, percent: boolean) => (v == null ? '—' : percent ? `${Math.round(v * 100)}%` : `${Math.round(v)}`)

// Pass / Review / Reject over the 50 pairs
export const DECISIONS = {
  D: { pass: 9, review: 25, reject: 16 },
  E: { pass: 15, review: 30, reject: 5 },
} as const
