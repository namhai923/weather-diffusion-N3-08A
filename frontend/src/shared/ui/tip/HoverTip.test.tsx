import { fireEvent, render, screen } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { describe, expect, it, vi } from 'vitest'
import { HoverTip, InfoIcon } from './HoverTip'

const tip = () =>
  render(
    <HoverTip id="about" className="extra" label={<InfoIcon label="About this" />}>
      Why it matters
    </HoverTip>,
  )

describe('HoverTip', () => {
  it('shows its popover while pointed at and describes the button with it', async () => {
    const user = userEvent.setup()
    tip()
    const button = screen.getByRole('button', { name: 'About this' })
    expect(button.parentElement).toHaveClass('hover-tip', 'extra')
    expect(screen.queryByRole('tooltip')).toBeNull()
    await user.hover(button)
    expect(screen.getByRole('tooltip')).toHaveTextContent('Why it matters')
    expect(button).toHaveAttribute('aria-expanded', 'true')
    expect(button).toHaveAccessibleDescription('Why it matters')
    await user.unhover(button)
    expect(screen.queryByRole('tooltip')).toBeNull()
    expect(button).not.toHaveAttribute('aria-describedby')
  })

  it('opens on keyboard focus and closes on Escape', async () => {
    const user = userEvent.setup()
    tip()
    await user.tab()
    expect(screen.getByRole('tooltip')).toHaveTextContent('Why it matters')
    await user.keyboard('{Escape}')
    expect(screen.queryByRole('tooltip')).toBeNull()
    await user.tab()
    expect(screen.queryByRole('tooltip')).toBeNull()
  })

  it('opens above its button, below only without room above', async () => {
    const user = userEvent.setup()
    tip()
    const button = screen.getByRole('button', { name: 'About this' })
    const at = vi.spyOn(button, 'getBoundingClientRect').mockReturnValue({ left: 100, top: 300, bottom: 316, width: 16 } as DOMRect)
    await user.hover(button)
    expect(screen.getByRole('tooltip')).toHaveStyle({ left: '108px', top: '294px' })
    expect(screen.getByRole('tooltip')).not.toHaveClass('below')
    at.mockReturnValue({ left: 100, top: 4, bottom: 20, width: 16 } as DOMRect) // scrolled to the top edge
    fireEvent.scroll(window)
    expect(screen.getByRole('tooltip')).toHaveClass('below')
    expect(screen.getByRole('tooltip')).toHaveStyle({ top: '26px' })
  })

  it('is not kept open by a click', () => {
    tip()
    const button = screen.getByRole('button', { name: 'About this' })
    fireEvent.click(button)
    expect(screen.queryByRole('tooltip')).toBeNull()
  })
})

describe('InfoIcon', () => {
  it('is an image when named, hidden otherwise', () => {
    const { container, rerender } = render(<InfoIcon label="More" />)
    expect(screen.getByRole('img', { name: 'More' })).toBeInTheDocument()
    rerender(<InfoIcon />)
    expect(container.querySelector('svg')).toHaveAttribute('aria-hidden', 'true')
  })
})
