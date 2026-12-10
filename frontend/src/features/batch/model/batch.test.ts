import { strFromU8, unzipSync } from 'fflate'
import { describe, expect, it } from 'vitest'
import type { Verification } from '../../../shared/api/client'
import { verification } from '../../../shared/api/fakeServer'
import { exportZip, resultsCsv, summarize, type BatchItem } from './batch'
import { parseBddLabels } from '../../../shared/lib/labels'
import { WEATHERS, look } from '../../../shared/lib/presets'

const rain = look(WEATHERS.find((p) => p.id === 'rain')!, 'day')

function item(fields: Partial<BatchItem> = {}): BatchItem {
  return {
    key: '0:rain',
    file: new File(['x'], 'b1c66a42-6f7d68ca.jpg', { type: 'image/jpeg' }),
    look: rain,
    boxes: [],
    hasLabels: false,
    status: 'waiting',
    job: null,
    result: null,
    error: null,
    seconds: null,
    endedAt: null,
    ...fields,
  }
}

const check = (fields: Partial<Verification>): Verification =>
  verification({ gt_boxes: 4, checkable: 4, baseline: 4, kept: 4, ...fields })

describe('parseBddLabels', () => {
  it('reads boxes per image stem and skips labels without a box', () => {
    const text = JSON.stringify([
      {
        name: 'b1c66a42-6f7d68ca.jpg',
        labels: [
          { category: 'car', box2d: { x1: 10, y1: 20, x2: 110, y2: 90 } },
          { category: 'lane', poly2d: [] },
          { category: 'car', box2d: { x1: 5, y1: 5, x2: 5, y2: 9 } }, // empty box
        ],
      },
      { name: 'empty.jpg', labels: null },
    ])
    const byImage = parseBddLabels(text)
    expect(byImage.get('b1c66a42-6f7d68ca')).toEqual([{ box: [10, 20, 110, 90], category: 'car' }])
    expect(byImage.get('empty')).toEqual([])
  })

  it('says what is wrong with a file that is not a label list', () => {
    expect(() => parseBddLabels('{')).toThrow('not JSON')
    expect(() => parseBddLabels('{"frames": []}')).toThrow('BDD100K label file')
  })
})

describe('summary and export', () => {
  const done = item({
    status: 'done',
    seconds: 12.34,
    result: { image: btoa('jpeg'), meta: { seed: 42 }, verification: check({ decision: 'review', kept: 3, reasons: ['lost a car, "big"'] }) },
  })
  const failed = item({ key: '1:rain', file: new File(['x'], 'other.jpg'), status: 'failed', error: 'server down' })

  it('counts decisions and kept labels', () => {
    const s = summarize([done, failed, item({ key: '2:rain' })])
    expect(s).toMatchObject({ review: 1, pass: 0, done: 1, failed: 1, kept: 3, baseline: 4 })
  })

  it('writes one CSV row per image and quotes reasons', () => {
    const lines = resultsCsv([done, failed]).trim().split('\n')
    expect(lines[0]).toMatch(/^image,output,weather,status,decision,kept,baseline/)
    expect(lines[1]).toContain('b1c66a42-6f7d68ca.jpg,b1c66a42-6f7d68ca_rain_s42.jpg,rain,done,review,3,4')
    expect(lines[1]).toContain(',"lost a car, ""big""",12.3')
    expect(lines[0]).toContain(',label_source,source_timeofday,source_weather,reasons,seconds')
    expect(lines[2]).toBe('other.jpg,,rain,failed,,,,,,,,,,,,server down,')
  })

  it('zips each finished image with its record and the CSV', () => {
    const files = unzipSync(exportZip([done, failed]))
    // one naming rule with the review export: {stem}_{weather}_s{seed}
    expect(Object.keys(files).sort()).toEqual(['b1c66a42-6f7d68ca_rain_s42.jpg', 'b1c66a42-6f7d68ca_rain_s42.json', 'results.csv'])
    expect(strFromU8(files['b1c66a42-6f7d68ca_rain_s42.jpg'])).toBe('jpeg')
    const record = JSON.parse(strFromU8(files['b1c66a42-6f7d68ca_rain_s42.json']))
    expect(record).toMatchObject({ source: 'b1c66a42-6f7d68ca.jpg', weather: 'rain', meta: { seed: 42 } })
    expect(record.verification.decision).toBe('review')
  })
})
