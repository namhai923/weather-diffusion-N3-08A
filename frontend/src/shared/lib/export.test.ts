import { unzipSync, strFromU8 } from 'fflate'
import { describe, expect, it } from 'vitest'
import type { GenerateResult } from '../api/client'
import { CHECK_COLUMNS, checkCells, outputName, stem, toCsv, zip } from './export'

describe('export', () => {
  it('names a generated image the same way everywhere', () => {
    expect(stem('b1c66a42-6f7d68ca.jpg')).toBe('b1c66a42-6f7d68ca')
    expect(outputName('b1c66a42-6f7d68ca.jpg', 'rain_night', 42)).toBe('b1c66a42-6f7d68ca_rain_night_s42')
  })

  it('fills the check columns from the result, or says why there is none', () => {
    const result = {
      image: 'AAAA',
      meta: {},
      verification: { kept: 3, baseline: 4, kept_rate: 0.75, reasons: ['1 of 4 lost', 'weather unsure'], label_source: 'labels' },
      source: { timeofday: 'daytime', weather: 'clear' },
    } as unknown as GenerateResult
    const cells = checkCells(result)
    expect(Object.keys(cells)).toEqual([...CHECK_COLUMNS])
    expect(cells).toMatchObject({ kept: 3, kept_rate: 0.75, source_weather: 'clear', reasons: '1 of 4 lost; weather unsure' })
    expect(checkCells(null, 'RuntimeError: out of memory').reasons).toBe('RuntimeError: out of memory')
    expect(checkCells({ image: '', meta: {}, verification: null, verification_error: 'check failed' }).reasons).toBe('check failed')
  })

  it('quotes CSV cells that need it and leaves missing values empty', () => {
    const csv = toCsv(['a', 'b', 'c'] as const, [{ a: 'x, "y"', b: null, c: 1.5 }])
    expect(csv).toBe('a,b,c\n"x, ""y""",,1.5\n')
  })

  it('zips text files and base64 JPEGs', () => {
    const files = unzipSync(zip({ 'notes.txt': 'hello', 'a.jpg': { jpegBase64: btoa('\xff\xd8') } }))
    expect(strFromU8(files['notes.txt'])).toBe('hello')
    expect([...files['a.jpg']]).toEqual([0xff, 0xd8])
  })
})
