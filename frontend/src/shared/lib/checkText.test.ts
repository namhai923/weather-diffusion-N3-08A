import { describe, expect, it } from 'vitest'
import { targetName } from './checkText'

describe('targetName', () => {
  it('keeps only the weather', () => {
    expect(targetName('a photo of a street at night')).toBe('night')
    expect(targetName('a photo of a snowy street')).toBe('a snowy street')
  })
})
