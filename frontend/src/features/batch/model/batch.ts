// Batch mode helpers: BDD label files, the run's items, the summary and the export.
import type { GenerateResult, Job, LabeledBox, Verification } from '../../../shared/api/client'
import { CHECK_COLUMNS, checkCells, outputName, toCsv, zip, type ZipEntry } from '../../../shared/lib/export'
import type { Look } from '../../../shared/lib/presets'

export type ItemStatus = 'waiting' | 'queued' | 'running' | 'done' | 'failed' | 'cancelled'

export type BatchItem = {
  key: string
  file: File
  look: Look // the weather at a time of day
  boxes: LabeledBox[]
  hasLabels: boolean // the labels file had this image
  status: ItemStatus
  job: Job | null // latest state while it runs, then the finished job (its steps); null on an older server
  result: GenerateResult | null
  error: string | null
  seconds: number | null // generation time on the server
  endedAt: number | null // ms, when it came back, failed or was cancelled (orders the processed list)
}

export const isFinished = (i: BatchItem) => i.status === 'done' || i.status === 'failed' || i.status === 'cancelled'

export type Summary = Record<Verification['decision'], number> & {
  done: number
  failed: number
  kept: number
  baseline: number
}

export function summarize(items: BatchItem[]): Summary {
  const s: Summary = { pass: 0, review: 0, reject: 0, done: 0, failed: 0, kept: 0, baseline: 0 }
  for (const i of items) {
    if (i.status === 'failed') s.failed++
    if (i.status !== 'done') continue
    s.done++
    const v = i.result?.verification
    if (!v) continue
    s[v.decision]++
    s.kept += v.kept
    s.baseline += v.baseline
  }
  return s
}

// The file name of a batch image (export.outputName).
export const itemName = (i: BatchItem) => outputName(i.file.name, i.look.id, i.look.weather.seed)

const CSV_COLUMNS = ['image', 'output', 'weather', 'status', 'decision', ...CHECK_COLUMNS, 'seconds'] as const

// One row per generated image, like results.csv of `python -m verify run`.
export function resultsCsv(items: BatchItem[]): string {
  return toCsv(
    CSV_COLUMNS,
    items.map((i) => ({
      image: i.file.name,
      output: i.status === 'done' ? `${itemName(i)}.jpg` : null,
      weather: i.look.id,
      status: i.status,
      decision: i.result?.verification?.decision,
      ...checkCells(i.result, i.error),
      seconds: i.seconds === null ? null : i.seconds.toFixed(1),
    })),
  )
}

// Zip of every finished image: {name}.jpg, {name}.json (meta, the check and the source file)
// and results.csv; names as export.outputName.
export function exportZip(items: BatchItem[]): Uint8Array {
  const files: Record<string, ZipEntry> = { 'results.csv': resultsCsv(items) }
  for (const i of items) {
    if (i.status !== 'done' || !i.result) continue
    const name = itemName(i)
    files[`${name}.jpg`] = { jpegBase64: i.result.image }
    const record = {
      source: i.file.name,
      weather: i.look.id,
      seed: i.look.weather.seed,
      meta: i.result.meta,
      verification: i.result.verification ?? null,
      verification_error: i.result.verification_error ?? null,
      source_look: i.result.source ?? null, // the photo's detected time of day and weather
    }
    files[`${name}.json`] = JSON.stringify(record, null, 2)
  }
  return zip(files)
}
