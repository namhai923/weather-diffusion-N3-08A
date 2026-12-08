// Labels for the photos: a BDD100K labels file, or JSON pasted instead. One module for the
// single and batch views: parsing, the rule that pasted labels win over the file, the error
// to show, and which labels go with which photo.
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
      'Each box must be [x1, y1, x2, y2] (4 numbers) or {"box": [x1, y1, x2, y2], "category": "car"}',
    )
  const boxes = value as (Box | LabeledBox)[]
  const bad = boxes
    .map((b) => (isBox(b) ? b : b.box))
    .find(([x1, y1, x2, y2]) => x2 <= x1 || y2 <= y1)
  if (bad) throw new Error(`Box [${bad.join(', ')}] needs x2 > x1 and y2 > y1`)
  return boxes
}

type BddFrame = {
  name?: unknown
  labels?: { category?: unknown; box2d?: { x1: number; y1: number; x2: number; y2: number } }[] | null
}

// Boxes per image (by file stem) from a BDD100K label file: the 2018 format
// (bdd100k_labels_images_*.json) or the 2020 detection format (det_*.json). Both are a list
// of frames with "name" and "labels" [{"category", "box2d": {x1, y1, x2, y2}}]; labels
// without a box (lanes, drivable area) are skipped.
export function parseBddLabels(text: string): Map<string, LabeledBox[]> {
  let frames: unknown
  try {
    frames = JSON.parse(text)
  } catch {
    throw new Error('The labels are not JSON')
  }
  if (!Array.isArray(frames)) throw new Error('Expected a BDD100K label file: a list of images with "name" and "labels"')
  const byImage = new Map<string, LabeledBox[]>()
  for (const frame of frames as BddFrame[]) {
    if (typeof frame?.name !== 'string') continue
    const boxes: LabeledBox[] = []
    for (const label of frame.labels ?? []) {
      const b = label.box2d
      if (!b || typeof label.category !== 'string') continue
      if (b.x2 > b.x1 && b.y2 > b.y1) boxes.push({ box: [b.x1, b.y1, b.x2, b.y2], category: label.category })
    }
    byImage.set(stem(frame.name), boxes)
  }
  return byImage
}

export const asLabeled = (b: Box | LabeledBox): LabeledBox => (Array.isArray(b) ? { box: b } : b)

// What can be pasted: "boxes" for one photo (single), or a BDD labels file's JSON (batch).
export type PasteKind = 'boxes' | 'bdd'

export type LabelsFile = { name: string; byImage: Map<string, LabeledBox[]> }

export type Labels = {
  // the labels sent with this photo; undefined when there are none for it
  forPhoto: (photoName: string) => LabeledBox[] | undefined
  from: 'pasted' | 'file' | null
  error: string | null // a bad file or bad pasted JSON: fix it before generating
}

// Pasted text wins over the file. Bad pasted JSON is an error, not a quiet fallback to the
// file: the photos would otherwise go out with labels the user did not mean.
export function resolveLabels(kind: PasteKind, file: LabelsFile | null, text: string, fileError: string | null = null): Labels {
  if (text.trim()) {
    try {
      if (kind === 'boxes') {
        const boxes = parseBoxes(text).map(asLabeled)
        return { forPhoto: () => boxes, from: 'pasted', error: null }
      }
      const byImage = parseBddLabels(text)
      return { forPhoto: (name) => byImage.get(stem(name)), from: 'pasted', error: null }
    } catch (e) {
      return { forPhoto: () => undefined, from: null, error: e instanceof Error ? e.message : String(e) }
    }
  }
  if (fileError) return { forPhoto: () => undefined, from: null, error: fileError }
  if (file) return { forPhoto: (name) => file.byImage.get(stem(name)), from: 'file', error: null }
  return { forPhoto: () => undefined, from: null, error: null }
}

// What the labels matched, next to the file name: "3 labels for this photo" (single view,
// kind "boxes") or "4 of 6 photos matched" (batch).
export function matchStatus(kind: PasteKind, labels: Labels, photos: File[]): string | null {
  if (!labels.from || photos.length === 0) return null
  const pasted = labels.from === 'pasted' ? ' (pasted)' : ''
  if (kind === 'boxes') {
    const found = labels.forPhoto(photos[0].name)
    if (!found) return 'this photo is not in it'
    return `${found.length} label${found.length === 1 ? '' : 's'} for this photo${pasted}`
  }
  const matched = photos.filter((p) => labels.forPhoto(p.name) !== undefined).length
  return `${matched} of ${photos.length} photos matched${pasted}`
}
