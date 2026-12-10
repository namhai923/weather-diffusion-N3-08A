import { render, screen } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { describe, expect, it } from 'vitest'
import { useMenu } from './useMenu'

function Picker() {
  const menu = useMenu()
  return (
    <div>
      <span className="menu-box" ref={menu.box}>
        <button ref={menu.button} type="button" {...menu.buttonProps} onClick={menu.toggle}>
          Pick
        </button>
        {menu.open && (
          <span {...menu.menuProps} aria-label="Pick">
            {['One', 'Two', 'Three'].map((n) => (
              <button key={n} type="button" role="menuitemradio" aria-checked={n === 'Two'} onClick={menu.close}>
                {n}
              </button>
            ))}
          </span>
        )}
      </span>
      <p>outside</p>
    </div>
  )
}

describe('useMenu', () => {
  it('opens on the chosen item, moves with the arrow keys and Home / End', async () => {
    render(<Picker />)
    const button = screen.getByRole('button', { name: 'Pick' })
    expect(button).toHaveAttribute('aria-expanded', 'false')
    await userEvent.click(button)
    expect(button).toHaveAttribute('aria-expanded', 'true')
    expect(screen.getByRole('menuitemradio', { name: 'Two' })).toHaveFocus()
    await userEvent.keyboard('{ArrowDown}')
    expect(screen.getByRole('menuitemradio', { name: 'Three' })).toHaveFocus()
    await userEvent.keyboard('{ArrowDown}')
    expect(screen.getByRole('menuitemradio', { name: 'One' })).toHaveFocus()
    await userEvent.keyboard('{End}')
    expect(screen.getByRole('menuitemradio', { name: 'Three' })).toHaveFocus()
    await userEvent.keyboard('{Home}')
    expect(screen.getByRole('menuitemradio', { name: 'One' })).toHaveFocus()
  })

  it('closes on Escape (focus back on the button) and on a click elsewhere', async () => {
    render(<Picker />)
    const button = screen.getByRole('button', { name: 'Pick' })
    await userEvent.click(button)
    await userEvent.keyboard('{Escape}')
    expect(screen.queryByRole('menu')).not.toBeInTheDocument()
    expect(button).toHaveFocus()
    await userEvent.click(button)
    await userEvent.click(screen.getByText('outside'))
    expect(screen.queryByRole('menu')).not.toBeInTheDocument()
  })
})
