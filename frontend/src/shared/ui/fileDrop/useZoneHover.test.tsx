import { render, screen } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { describe, expect, it } from 'vitest'
import { useZoneHover } from './useFileDrop'

function Zone() {
  const { hovered, hoverProps } = useZoneHover()
  return (
    <div data-testid="zone" className={hovered ? 'hovered' : undefined} {...hoverProps}>
      zone
    </div>
  )
}

describe('useZoneHover', () => {
  it('wakes the zone while a mouse points at it', async () => {
    const user = userEvent.setup()
    render(<Zone />)
    const zone = screen.getByTestId('zone')
    await user.hover(zone)
    expect(zone).toHaveClass('hovered')
    await user.unhover(zone)
    expect(zone).not.toHaveClass('hovered')
  })

  it('stays calm for a touch', async () => {
    const user = userEvent.setup()
    render(<Zone />)
    const zone = screen.getByTestId('zone')
    await user.pointer({ keys: '[TouchA>]', target: zone })
    expect(zone).not.toHaveClass('hovered')
  })
})
