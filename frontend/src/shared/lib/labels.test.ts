import { describe, expect, it } from 'vitest'
import { EMPTY_DRAFT, entryLines, fillLabels, importLabels, matchStatus, parseBddLabels, resolveLabels, type PasteKind } from './labels'

const photo = (name: string) => new File(['x'], name, { type: 'image/jpeg' })
const car = { box: [1, 2, 30, 40] as [number, number, number, number], category: 'car' }
const typed = (text: string) => ({ ...EMPTY_DRAFT, text })
const imported = (kind: PasteKind, text: string, photos: string[]) =>
  fillLabels(kind, importLabels(kind, 'labels.json', text), photos)
const bdd = (name: string) => JSON.stringify([{ name, labels: [{ category: 'bus', box2d: { x1: 0, y1: 0, x2: 9, y2: 9 } }] }])

describe('importing a file', () => {
  const two = JSON.stringify([
    { name: 'a.jpg', labels: [{ category: 'car', box2d: { x1: 1, y1: 2, x2: 30, y2: 40 } }] },
    { name: 'b.jpg', labels: [{ category: 'bus', box2d: { x1: 0, y1: 0, x2: 9, y2: 9 } }] },
    { name: 'z.jpg', labels: [] },
  ])

  it("fills in only this photo's labels, one per line, ready to edit", () => {
    const draft = imported('boxes', two, ['a.jpg'])
    expect(draft.text).toBe('[\n  {"category": "car", "box": [1, 2, 30, 40]}\n]')
    expect(resolveLabels('boxes', draft).forPhoto('a.jpg')).toEqual([car])
  })

  it('keeps what was changed for a photo when another one comes and goes', () => {
    const edited = { ...imported('boxes', two, ['a.jpg']), text: '[[5, 5, 10, 10]]' }
    const other = fillLabels('boxes', edited, ['b.jpg'])
    expect(resolveLabels('boxes', other).forPhoto('b.jpg')?.[0].category).toBe('bus')
    expect(fillLabels('boxes', other, ['b.jpg'])).toBe(other) // nothing more to fill in
    const back = fillLabels('boxes', other, ['a.jpg'])
    expect(resolveLabels('boxes', back).forPhoto('a.jpg')).toEqual([{ box: [5, 5, 10, 10] }])
    const missing = fillLabels('boxes', back, ['c.jpg'])
    expect(missing.text).toBe('')
    expect(matchStatus('boxes', resolveLabels('boxes', missing), [photo('c.jpg')])).toBe('this photo is not in it')
  })

  it('takes plain boxes too, and puts a broken file in the box to be fixed', () => {
    expect(imported('boxes', '[[1,2,3,4]]', ['a.jpg']).text).toBe('[\n  [1, 2, 3, 4]\n]')
    expect(imported('bdd', '[{', ['a.jpg']).text).toBe('[{')
    expect(resolveLabels('bdd', imported('bdd', 'x'.repeat(300_000), [])).error).toBe('labels.json: not a labels file')
  })

  it('adds the entries of a batch as its photos come in, keeping the edits', () => {
    const first = imported('bdd', two, ['a.jpg'])
    expect(first.text).not.toContain('b.jpg')
    const edited = { ...first, text: first.text.replace('"car"', '"truck"') }
    // a photo added a moment ago has its labels before they are in the text
    expect(resolveLabels('bdd', edited).forPhoto('b.jpg')).toHaveLength(1)
    const both = fillLabels('bdd', edited, ['a.jpg', 'b.jpg', 'c.jpg'])
    const labels = resolveLabels('bdd', both)
    expect(labels.forPhoto('a.jpg')?.[0].category).toBe('truck')
    expect(labels.forPhoto('b.jpg')?.[0].category).toBe('bus')
    expect(matchStatus('bdd', labels, [photo('a.jpg'), photo('b.jpg'), photo('c.jpg')])).toBe('2 of 3 photos matched')
    // an entry taken out of the text stays out
    expect(resolveLabels('bdd', { ...both, text: '[]' }).forPhoto('b.jpg')).toBeUndefined()
  })
})

describe('resolveLabels', () => {
  it('takes boxes, or a whole labels file, as text', () => {
    expect(resolveLabels('boxes', typed('[[5, 5, 10, 10]]')).forPhoto('a.jpg')).toEqual([{ box: [5, 5, 10, 10] }])
    const labels = resolveLabels('boxes', typed(bdd('b.jpg')))
    expect(labels.forPhoto('b.jpg')).toEqual([{ box: [0, 0, 9, 9], category: 'bus' }])
    expect(labels.forPhoto('a.jpg')).toBeUndefined()
  })

  it('says which line is wrong, and sends nothing until it is fixed', () => {
    for (const kind of ['boxes', 'bdd'] as const) {
      const labels = resolveLabels(kind, typed('[{'))
      expect(labels.error).toMatch(/JSON/)
      expect(labels.given).toBe(false)
      expect(labels.forPhoto('a.jpg')).toBeUndefined()
    }
    const comma = resolveLabels('boxes', typed('[\n  [1, 2, 3, 4]\n  [5, 6, 7, 8]\n]'))
    expect(comma.error).toBe('Line 2: a comma is missing at the end')
    expect(comma.errorLine).toBe(2)
  })

  it('has none without text', () => {
    expect(resolveLabels('bdd', EMPTY_DRAFT)).toMatchObject({ given: false, error: null })
  })
})

describe('entryLines', () => {
  it('finds the lines of each label', () => {
    const text = '[\n  [1, 2, 3, 4],\n  {\n    "category": "a]b", "box": [1, 2, 3, 4]\n  }\n]'
    expect(entryLines(text)).toEqual([
      [1, 1],
      [2, 4],
    ])
  })
})

describe('parseBddLabels', () => {
  const label = { category: 'car', box2d: { x1: 1, y1: 2, x2: 30, y2: 40 } }
  const lane = { category: 'lane', poly2d: [] }
  const oneImage = { name: 'a', attributes: { weather: 'clear' }, labels: [lane, label] }
  it.each([
    ['one image', oneImage],
    ['one image, labels/100k', { name: 'a', frames: [{ timestamp: 10000, objects: [lane, label] }] }],
    ['a list of images', [oneImage, { name: 'b.jpg', labels: null }]],
    ['a dataset', { frames: [{ ...oneImage, name: 'a.jpg' }], config: {} }],
  ])('reads %s', (_, value) => {
    const text = JSON.stringify(value)
    for (const kind of ['boxes', 'bdd'] as const) {
      expect(resolveLabels(kind, typed(text)).forPhoto('a.jpg')).toEqual([car]) // pasted
      const draft = imported(kind, text, ['a.jpg'])
      expect(resolveLabels(kind, draft)).toMatchObject({ error: null, given: true })
      expect(resolveLabels(kind, draft).forPhoto('a.jpg')).toEqual([car])
    }
  })

  it('takes labels that name no image: for the one photo, or the photo named like the file', () => {
    const bare = JSON.stringify([label])
    expect(resolveLabels('boxes', typed(bare)).forPhoto('a.jpg')).toEqual([car])
    expect(resolveLabels('boxes', imported('boxes', JSON.stringify({ labels: [label] }), ['a.jpg'])).forPhoto('a.jpg')).toEqual([car])
    const draft = fillLabels('bdd', importLabels('bdd', 'a.json', JSON.stringify({ labels: [label] })), ['a.jpg'])
    expect(resolveLabels('bdd', draft).forPhoto('a.jpg')).toEqual([car])
  })

  it('still says what is wrong with something else', () => {
    expect(resolveLabels('boxes', typed('{"a": 1}')).error).toMatch(/^Each box must be/)
    expect(resolveLabels('bdd', typed('{"a": 1}')).error).toMatch(/^Expected BDD100K labels/)
  })

  it('keys boxes by file stem', () => {
    expect(parseBddLabels(bdd('dir/b.jpg')).get('dir/b')).toHaveLength(1)
  })
})
