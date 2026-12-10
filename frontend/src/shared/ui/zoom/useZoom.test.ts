import { describe, expect, it } from 'vitest'
import { FIT, MAX_ZOOM, clampView, zoomAt, zoomToBox } from './useZoom'

const W = 1600
const H = 900

describe('zoom', () => {
  it('keeps the point under the pointer still', () => {
    const v = zoomAt(FIT, 2, 400, 300, W, H)
    expect(v.s).toBe(2)
    // image point under (400, 300) before: (400, 300); after: x + 400 * s
    expect(v.x + 400 * v.s).toBeCloseTo(400)
    expect(v.y + 300 * v.s).toBeCloseTo(300)
  })

  it('stays between fit and the largest zoom', () => {
    expect(zoomAt(FIT, 0.5, 10, 10, W, H)).toMatchObject({ s: 1, x: 0, y: 0 })
    expect(zoomAt(FIT, 100, 10, 10, W, H).s).toBe(MAX_ZOOM)
  })

  it('never shows an empty edge', () => {
    expect(clampView({ s: 2, x: 50, y: -5000, smooth: false }, W, H)).toMatchObject({ x: 0, y: H - H * 2 })
  })

  it('zooms to a box and centres it', () => {
    // 1280x720 image fills the 16:9 viewport: k = 1.25
    const v = zoomToBox([600, 300, 680, 380], { w: 1280, h: 720 }, W, H)
    expect(v.s).toBeGreaterThan(1)
    const cx = 640 * 1.25
    const cy = 340 * 1.25
    expect(v.x + cx * v.s).toBeCloseTo(W / 2)
    expect(v.y + cy * v.s).toBeCloseTo(H / 2)
  })
})
