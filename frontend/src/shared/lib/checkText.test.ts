import { describe, expect, it } from 'vitest'
import { plainReason, targetName } from './checkText'

describe('plainReason', () => {
  it.each([
    ['1 of 2 labeled objects kept (0.50 < 0.70); 1 lost', '1 of 2 labels lost'],
    ['4 of 6 objects detected on the original kept (0.67 < 0.70); 2 lost', '2 of 6 objects lost'],
    ['large car lost (box 3)', 'A large car was lost'],
    ["does not look like 'a photo of a street in heavy rain' to CLIP (0.31 < 0.50)", "Doesn't look like heavy rain"],
    ['weather not checked: no weather or time-of-day change to check', 'Weather not checked'],
    ['no labeled objects to check', 'Nothing to check'],
    ['none of the 2 labeled objects can be checked by the detector (e.g. traffic signs)', 'Nothing could be checked'],
    ['the detector found none of the 3 labeled objects on the original, so there is nothing to compare', 'Nothing could be checked'],
    ['something new', 'something new'],
  ])('%s', (reason, plain) => expect(plainReason(reason)).toBe(plain))
})

describe('targetName', () => {
  it('keeps only the weather', () => {
    expect(targetName('a photo of a street at night')).toBe('night')
    expect(targetName('a photo of a snowy street')).toBe('a snowy street')
  })
})
