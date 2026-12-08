import { describe, expect, it } from 'vitest'
import { matchStatus, parseBddLabels, resolveLabels, type LabelsFile } from './labels'

const photo = (name: string) => new File(['x'], name, { type: 'image/jpeg' })
const car = { box: [1, 2, 30, 40] as [number, number, number, number], category: 'car' }
const file: LabelsFile = { name: 'labels.json', byImage: new Map([['a', [car]]]) }
const bdd = (name: string) => JSON.stringify([{ name, labels: [{ category: 'bus', box2d: { x1: 0, y1: 0, x2: 9, y2: 9 } }] }])

describe('resolveLabels', () => {
  it('matches the file by photo stem', () => {
    const labels = resolveLabels('bdd', file, '')
    expect(labels.from).toBe('file')
    expect(labels.forPhoto('a.jpg')).toEqual([car])
    expect(labels.forPhoto('b.jpg')).toBeUndefined()
  })

  it('lets pasted labels win over the file, in both views', () => {
    const batch = resolveLabels('bdd', file, bdd('b.jpg'))
    expect(batch.from).toBe('pasted')
    expect(batch.forPhoto('a.jpg')).toBeUndefined()
    expect(batch.forPhoto('b.png')?.[0].category).toBe('bus')

    const single = resolveLabels('boxes', file, '[[5, 5, 10, 10]]')
    expect(single.forPhoto('a.jpg')).toEqual([{ box: [5, 5, 10, 10] }]) // any photo, pasted boxes
  })

  it('reports bad pasted JSON instead of quietly using the file', () => {
    for (const kind of ['boxes', 'bdd'] as const) {
      const labels = resolveLabels(kind, file, '[{')
      expect(labels.error).toMatch(/JSON/)
      expect(labels.from).toBeNull()
      expect(labels.forPhoto('a.jpg')).toBeUndefined()
    }
  })

  it('reports a bad file', () => {
    const labels = resolveLabels('bdd', null, '', 'labels.json: The labels are not JSON')
    expect(labels.error).toBe('labels.json: The labels are not JSON')
  })
})

describe('matchStatus', () => {
  it('says what the labels matched', () => {
    expect(matchStatus('boxes', resolveLabels('boxes', file, ''), [photo('a.jpg')])).toBe('1 label for this photo')
    expect(matchStatus('boxes', resolveLabels('boxes', file, ''), [photo('c.jpg')])).toBe('this photo is not in it')
    expect(matchStatus('bdd', resolveLabels('bdd', file, bdd('b.jpg')), [photo('a.jpg'), photo('b.jpg')])).toBe(
      '1 of 2 photos matched (pasted)',
    )
    expect(matchStatus('bdd', resolveLabels('bdd', null, ''), [photo('a.jpg')])).toBeNull()
  })
})

describe('parseBddLabels', () => {
  it('keys boxes by file stem', () => {
    expect(parseBddLabels(bdd('dir/b.jpg')).get('dir/b')).toHaveLength(1)
  })
})
