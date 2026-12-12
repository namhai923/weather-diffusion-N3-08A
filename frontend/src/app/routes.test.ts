import { describe, expect, it } from 'vitest'
import { isAppPath, legacyHashPath } from './routes'

describe('routes', () => {
  it('moves the old hash links into /app', () => {
    expect(legacyHashPath('#/')).toBe('/app')
    expect(legacyHashPath('#/batch')).toBe('/app/batch')
    expect(legacyHashPath('#/batch/0%3Arain')).toBe('/app/batch/0%3Arain')
    expect(legacyHashPath('#/review/abc')).toBe('/app/review/abc')
    expect(legacyHashPath('#batch')).toBe('/app/batch')
    expect(legacyHashPath('#review')).toBe('/app/review')
  })

  it('leaves the landing page anchors alone', () => {
    expect(legacyHashPath('')).toBeNull()
    expect(legacyHashPath('#how-it-works')).toBeNull()
    expect(legacyHashPath('#top')).toBeNull()
  })

  it('knows which paths are the app', () => {
    expect(isAppPath('/app')).toBe(true)
    expect(isAppPath('/app/review/x')).toBe(true)
    expect(isAppPath('/')).toBe(false)
    expect(isAppPath('/application')).toBe(false)
  })
})
