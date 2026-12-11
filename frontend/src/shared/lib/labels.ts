// Labels for the photos: one JSON text, typed, pasted or filled in from a BDD100K labels file.
// One module for the single and batch views: parsing, filling the text from a file, the error to
// show, and which labels go with which photo.
import type { Box, LabeledBox } from '../api/client'
import { stem } from './export'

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
      'Each box must be [x1, y1, x2, y2] (4 numbers) or {"box": [x1, y1, x2, y2], "category": "car"}, or BDD100K labels with "box2d"',
    )
  const boxes = value as (Box | LabeledBox)[]
  const bad = boxes
    .map((b) => (isBox(b) ? b : b.box))
    .find(([x1, y1, x2, y2]) => x2 <= x1 || y2 <= y1)
  if (bad) throw new Error(`Box [${bad.join(', ')}] needs x2 > x1 and y2 > y1`)
  return boxes
}

type BddLabel = { category?: unknown; box?: unknown; box2d?: { x1?: unknown; y1?: unknown; x2?: unknown; y2?: unknown } | null }
type BddFrame = { name?: unknown; labels?: unknown; objects?: unknown; frames?: unknown }

const isObject = (v: unknown): v is Record<string, unknown> => typeof v === 'object' && v !== null && !Array.isArray(v)
const hasLabels = (v: unknown) =>
  isObject(v) && (Array.isArray(v.labels) || Array.isArray(v.objects) || (Array.isArray(v.frames) && v.frames.length > 0))

// The images of a BDD100K label file, in any of its layouts; null when it is none of them:
// - a list of images: [{"name", "labels": [...]}, ...] (2018 bdd100k_labels_images_*, 2020 det_*)
// - one image: {"name", "labels": [...]}, or with "frames": [{"objects": [...]}] (labels/100k/*.json)
// - a dataset: {"frames": [{"name", "labels"}, ...]}
// - the labels alone: [{"category", "box2d"}, ...] (an image with no name)
function bddFrames(value: unknown): BddFrame[] | null {
  if (Array.isArray(value)) {
    if (value.some((v) => isObject(v) && (typeof v.name === 'string' || hasLabels(v)))) return value.filter(isObject)
    if (value.some((v) => isObject(v) && isObject(v.box2d))) return [{ labels: value }]
    return null
  }
  if (!isObject(value) || !hasLabels(value)) return null
  const { frames } = value
  const dataset = Array.isArray(frames) && frames.some((f) => isObject(f) && (f.name !== undefined || Array.isArray(f.labels)))
  return dataset && !Array.isArray(value.labels) ? frames.filter(isObject) : [value]
}

// One image's labels, wherever its layout keeps them.
function labelsOf(frame: BddFrame): BddLabel[] {
  const own = [frame.labels, frame.objects].find(Array.isArray)
  if (own) return own.filter(isObject)
  return Array.isArray(frame.frames) ? frame.frames.filter(isObject).flatMap(labelsOf) : []
}

const NO_NAME = '' // the key of labels that do not say which image they are for

// Boxes per image (by file stem) from BDD100K labels (layouts above). Each label is
// {"category", "box2d": {x1, y1, x2, y2}} or the app's own shorter "box": [x1, y1, x2, y2];
// labels without a box (lanes, drivable area) are skipped.
export function parseBddLabels(text: string): Map<string, LabeledBox[]> {
  let value: unknown
  try {
    value = JSON.parse(text)
  } catch {
    throw new Error('The labels are not JSON')
  }
  const frames = Array.isArray(value) && value.length === 0 ? [] : bddFrames(value)
  if (!frames) throw new Error('Expected BDD100K labels: one image, or a list of images, with "name" and "labels"')
  const byImage = new Map<string, LabeledBox[]>()
  for (const frame of frames) {
    const boxes: LabeledBox[] = []
    for (const { category, box, box2d } of labelsOf(frame)) {
      const b = isBox(box) ? box : [box2d?.x1, box2d?.y1, box2d?.x2, box2d?.y2]
      if (!isBox(b) || typeof category !== 'string') continue
      const [x1, y1, x2, y2] = b
      if (x2 > x1 && y2 > y1) boxes.push({ box: [x1, y1, x2, y2], category })
    }
    byImage.set(typeof frame.name === 'string' ? stem(frame.name) : NO_NAME, boxes)
  }
  return byImage
}

export const asLabeled = (b: Box | LabeledBox): LabeledBox => (Array.isArray(b) ? { box: b } : b)

// BDD100K labels where boxes are expected. (Bad JSON is left to the parsers, which say what is
// wrong.)
export function isBddLabels(text: string): boolean {
  try {
    return bddFrames(JSON.parse(text)) !== null
  } catch {
    return false
  }
}

// What can be pasted: "boxes" (or a whole labels file) for one photo (single), or a BDD labels file's JSON (batch).
export type PasteKind = 'boxes' | 'bdd'

export type LabelsFile = { name: string; byImage: Map<string, LabeledBox[]> }

// The labels box of a view. The text is the one source of labels: an imported file only fills it
// in, and only with the labels of the photos at hand (a full BDD100K file holds thousands), the
// rest coming in as photos are added.
export type LabelsDraft = {
  text: string
  file: LabelsFile | null
  filled: string[] // stems of the photos whose labels the text already took from the file
  error: string | null // a file that could not be read at all
}
export const EMPTY_DRAFT: LabelsDraft = { text: '', file: null, filled: [], error: null }

// JSON on one line, with spaces as a person would write it.
function inline(v: unknown): string {
  if (Array.isArray(v)) return `[${v.map(inline).join(', ')}]`
  if (typeof v === 'object' && v !== null)
    return `{${Object.entries(v)
      .map(([k, x]) => `${JSON.stringify(k)}: ${inline(x)}`)
      .join(', ')}}`
  return JSON.stringify(v)
}

// A list with one entry per line.
const list = (entries: string[], pad: string) =>
  entries.length ? `[\n${entries.map((e) => `${pad}  ${e}`).join(',\n')}\n${pad}]` : '[]'

const boxesText = (labels: LabeledBox[]) =>
  list(
    labels.map((l) => inline(l.category === undefined ? l.box : { category: l.category, box: l.box })),
    '',
  )

const framesText = (frames: unknown[]) =>
  list(
    frames.map((f) => {
      const labels = (f as BddFrame | null)?.labels
      if (!Array.isArray(labels)) return inline(f)
      const rest = Object.entries(f as object).filter(([k]) => k !== 'labels')
      const lines = list(labels.map(inline), '  ')
      return `{${[...rest.map(([k, v]) => `${JSON.stringify(k)}: ${inline(v)}`), `"labels": ${lines}`].join(', ')}}`
    }),
    '',
  )

const MAX_RAW = 200_000 // characters of a file we cannot parse that still go in the box to be fixed

// A chosen or dropped file takes the box over. One that is not right goes in as it is, so the
// mistake can be seen and fixed there.
export function importLabels(kind: PasteKind, name: string, text: string): LabelsDraft {
  if (kind === 'bdd' || isBddLabels(text)) {
    try {
      const byImage = parseBddLabels(text)
      const unnamed = byImage.get(NO_NAME)
      if (unnamed) {
        // one photo: its labels; a batch: the labels file is named like its photo
        if (kind === 'boxes' && byImage.size === 1) return { ...EMPTY_DRAFT, text: boxesText(unnamed) }
        byImage.delete(NO_NAME)
        byImage.set(stem(name), unnamed)
      }
      return { ...EMPTY_DRAFT, file: { name, byImage } }
    } catch {
      /* goes in as it is */
    }
  }
  if (kind === 'boxes') {
    try {
      return { ...EMPTY_DRAFT, text: boxesText(parseBoxes(text).map(asLabeled)) }
    } catch {
      /* goes in as it is */
    }
  }
  if (text.length > MAX_RAW) return { ...EMPTY_DRAFT, error: `${name}: not a labels file` }
  return { ...EMPTY_DRAFT, text }
}

// The box with the file's labels for these photos in it (the same draft when there is nothing to
// add). Single (one photo): its labels, and what was changed for the photo before is kept for when
// it comes back. Batch: an entry per photo, added at the end.
export function fillLabels(kind: PasteKind, draft: LabelsDraft, photoNames: string[]): LabelsDraft {
  const { file, filled, text } = draft
  if (!file || photoNames.length === 0) return draft
  if (kind === 'boxes') {
    const now = stem(photoNames[0])
    const before = filled[0]
    if (before === now) return draft
    const byImage = new Map(file.byImage)
    if (before !== undefined) {
      try {
        if (text.trim()) byImage.set(before, parseBoxes(text).map(asLabeled))
        else byImage.delete(before)
      } catch {
        /* not readable yet: the file's own labels stay */
      }
    }
    const labels = byImage.get(now)
    return { ...draft, file: { ...file, byImage }, text: labels ? boxesText(labels) : '', filled: [now] }
  }
  const fresh = photoNames.filter((n) => file.byImage.has(stem(n)) && !filled.includes(stem(n)))
  if (fresh.length === 0) return draft
  let frames: unknown = []
  try {
    if (text.trim()) frames = JSON.parse(text)
  } catch {
    return draft // being edited: once it reads as JSON again
  }
  if (!Array.isArray(frames)) return draft
  const added = fresh.map((name) => ({
    name,
    labels: file.byImage.get(stem(name))!.map(({ box, category }) => ({ category, box })),
  }))
  return { ...draft, text: framesText([...frames, ...added]), filled: [...filled, ...fresh.map(stem)] }
}

export type Labels = {
  // the labels sent with this photo; undefined when there are none for it
  forPhoto: (photoName: string) => LabeledBox[] | undefined
  given: boolean // there are labels at all
  error: string | null // to fix before generating
  errorLine: number | null // the line of the text it is on, from 1
}

// Where JSON breaks: the line, from the browser's own message, and what is wrong there.
function jsonProblem(text: string): { line: number; message: string } | null {
  try {
    JSON.parse(text)
    return null
  } catch (e) {
    const said = e instanceof Error ? e.message : ''
    const at = /position (\d+)/.exec(said)
    const onLine = /line (\d+)/.exec(said)
    const lines = text.trimEnd().split('\n')
    const found = at ? text.slice(0, Number(at[1])).split('\n').length : onLine ? Number(onLine[1]) : lines.length
    const line = Math.min(found, lines.length)
    // the parser trips over the next entry; what is missing is the comma before it
    if (/[}\]]\s*$/.test(lines[line - 2] ?? '') && /^\s*[{[]/.test(lines[line - 1]))
      return { line: line - 1, message: `Line ${line - 1}: a comma is missing at the end` }
    return { line, message: `Line ${line}: this is not valid JSON` }
  }
}

// What goes with each photo. Bad JSON is an error, not "no labels": the photos would otherwise
// go out without the labels the user meant.
export function resolveLabels(kind: PasteKind, draft: LabelsDraft): Labels {
  const { text, file, filled } = draft
  const none = { forPhoto: () => undefined, given: false, errorLine: null }
  if (draft.error) return { ...none, error: draft.error }
  // a photo added a moment ago, whose labels are not in the text yet
  const waiting = (name: string) => (filled.includes(stem(name)) ? undefined : file?.byImage.get(stem(name)))
  if (!text.trim()) return { ...none, forPhoto: waiting, given: file !== null, error: null }
  const problem = jsonProblem(text)
  if (problem) return { ...none, error: problem.message, errorLine: problem.line }
  try {
    if (kind === 'boxes' && !isBddLabels(text)) {
      const boxes = parseBoxes(text).map(asLabeled)
      return { forPhoto: () => boxes, given: true, error: null, errorLine: null }
    }
    const byImage = parseBddLabels(text)
    const unnamed = kind === 'boxes' ? byImage.get(NO_NAME) : undefined // pasted for the one photo
    return { forPhoto: (name) => byImage.get(stem(name)) ?? unnamed ?? waiting(name), given: true, error: null, errorLine: null }
  } catch (e) {
    return { ...none, error: e instanceof Error ? e.message : String(e) }
  }
}

// What the labels matched: "3 labels for this photo" (single view, kind "boxes") or
// "4 of 6 photos matched" (batch).
export function matchStatus(kind: PasteKind, labels: Labels, photos: File[]): string | null {
  if (!labels.given || photos.length === 0) return null
  if (kind === 'boxes') {
    const found = labels.forPhoto(photos[0].name)
    if (!found) return 'this photo is not in it'
    return `${found.length} label${found.length === 1 ? '' : 's'} for this photo`
  }
  const matched = photos.filter((p) => labels.forPhoto(p.name) !== undefined).length
  return `${matched} of ${photos.length} photos matched`
}

// The lines each entry of the text's list takes ([first, last], from 0), to link a line to its
// box on the photo. For a plain list of boxes that reads as JSON.
export function entryLines(text: string): [number, number][] {
  const entries: [number, number][] = []
  let depth = 0
  let line = 0
  let first = 0
  let inString = false
  for (let k = 0; k < text.length; k++) {
    const c = text[k]
    if (c === '\n') line++
    if (inString) {
      if (c === '\\') k++
      else if (c === '"') inString = false
    } else if (c === '"') inString = true
    else if (c === '[' || c === '{') {
      if (++depth === 2) first = line
    } else if (c === ']' || c === '}') {
      if (depth-- === 2) entries.push([first, line])
    }
  }
  return entries
}
