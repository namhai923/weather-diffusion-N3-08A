import { describe, expect, it } from 'vitest'
import { MOVER_BOX, MOVERS, rideAt } from './street'

// the bike's label box on the picture at a share of its ride
const boxAt = (id: string, t: number) => {
  const f = rideAt(MOVERS.find((m) => m.id === id)!, t)
  return { left: f.x + MOVER_BOX.x * f.s, right: f.x + (MOVER_BOX.x + MOVER_BOX.w) * f.s, opacity: f.opacity }
}

describe('the motorbikes', () => {
  it('ride past the camera and out of the picture, never popping in or out close up', () => {
    expect(boxAt('lp-moto-in', 1).right).toBeLessThan(0)
    expect(boxAt('lp-moto-out', 0).left).toBeGreaterThan(1280)
    // they only appear or fade at the far end, where they are small
    expect(boxAt('lp-moto-in', 0).opacity).toBe(0)
    expect(boxAt('lp-moto-out', 1).opacity).toBe(0)
    expect(boxAt('lp-moto-in', 0.99).opacity).toBe(1)
    expect(boxAt('lp-moto-out', 0.01).opacity).toBe(1)
  })
})
