import { render, renderHook, screen, waitFor } from '@testing-library/react'
import { afterEach, describe, expect, it } from 'vitest'
import { Bump } from './Bump'
import { Confetti } from './Confetti'
import { prefersMotion } from './prefersMotion'
import { installRipple } from './ripple'
import { setReducedMotion } from './testMotion'
import { useCountUp } from './useCountUp'

afterEach(() => setReducedMotion(null))

const press = (el: Element, init: MouseEventInit = {}) =>
  el.dispatchEvent(new MouseEvent('pointerdown', { bubbles: true, button: 0, clientX: 10, clientY: 5, ...init }))

describe('prefersMotion', () => {
  it('is off when the browser cannot say (jsdom)', () => {
    expect(prefersMotion()).toBe(false)
  })

  it('follows the reduced-motion setting', () => {
    setReducedMotion(false)
    expect(prefersMotion()).toBe(true)
    setReducedMotion(true)
    expect(prefersMotion()).toBe(false)
  })
})

describe('installRipple', () => {
  it('adds a ripple to a pressed button and removes it when it ends', () => {
    setReducedMotion(false)
    const remove = installRipple()
    render(
      <button type="button" className="primary">
        <b>Go</b>
      </button>,
    )
    const button = screen.getByRole('button', { name: 'Go' })
    press(screen.getByText('Go')) // from a child of the button
    const ripple = button.querySelector('.ripple-layer > .ripple')
    expect(ripple!.parentElement).toHaveAttribute('aria-hidden', 'true')
    ripple!.dispatchEvent(new Event('animationend'))
    expect(button.querySelector('.ripple-layer')).toBeNull()
    remove()
  })

  it('echoes a press on a weather chip, not on a disabled one', () => {
    setReducedMotion(false)
    const remove = installRipple()
    render(
      <>
        <label className="chip">
          <input type="radio" name="w" />
          Rainy
        </label>
        <label className="chip">
          <input type="radio" name="w" disabled />
          Foggy
        </label>
      </>,
    )
    press(screen.getByText('Rainy'))
    press(screen.getByText('Foggy'))
    expect(screen.getByText('Rainy').querySelector('.ripple')).not.toBeNull()
    expect(screen.getByText('Foggy').querySelector('.ripple')).toBeNull()
    remove()
  })

  it('leaves disabled buttons, other buttons, other mouse buttons and reduced motion alone', () => {
    setReducedMotion(false)
    const remove = installRipple()
    render(
      <>
        <button type="button" className="primary" disabled>
          Off
        </button>
        <button type="button">Plain</button>
        <button type="button" className="secondary">
          Side
        </button>
      </>,
    )
    press(screen.getByRole('button', { name: 'Off' }))
    press(screen.getByRole('button', { name: 'Plain' }))
    press(screen.getByRole('button', { name: 'Side' }), { button: 2 })
    setReducedMotion(true)
    press(screen.getByRole('button', { name: 'Side' }))
    expect(document.querySelector('.ripple')).toBeNull()
    remove()
  })

  it('stops after its remover runs', () => {
    setReducedMotion(false)
    installRipple()()
    render(
      <button type="button" className="primary">
        Go
      </button>,
    )
    press(screen.getByRole('button', { name: 'Go' }))
    expect(document.querySelector('.ripple')).toBeNull()
  })
})

describe('Bump', () => {
  it('bumps when the value changes, not when it first shows', () => {
    const { rerender } = render(<Bump value={3} />)
    expect(screen.getByText('3')).not.toHaveClass('bump')
    rerender(<Bump value={4} />)
    expect(screen.getByText('4')).toHaveClass('bump')
    rerender(<Bump value={4} />)
    expect(screen.getByText('4')).toHaveClass('bump')
  })
})

describe('useCountUp', () => {
  it('is the target at once without motion', () => {
    const { result, rerender } = renderHook(({ n }) => useCountUp(n), { initialProps: { n: 7 } })
    expect(result.current).toBe(7)
    rerender({ n: 2 })
    return waitFor(() => expect(result.current).toBe(2))
  })

  it('counts up from 0 to the target with motion', async () => {
    setReducedMotion(false)
    const { result } = renderHook(() => useCountUp(10, 60))
    expect(result.current).toBe(0)
    await waitFor(() => expect(result.current).toBe(10))
  })

  it("with from 'last' counts on from the number shown, not from 0", async () => {
    setReducedMotion(false)
    const seen: number[] = []
    const { result, rerender } = renderHook(({ n }) => {
      const v = useCountUp(n, 60, 'last')
      seen.push(v)
      return v
    }, { initialProps: { n: 10 } })
    await waitFor(() => expect(result.current).toBe(10))
    seen.length = 0
    rerender({ n: 20 })
    await waitFor(() => expect(result.current).toBe(20))
    expect(Math.min(...seen)).toBeGreaterThanOrEqual(10)
  })
})

describe('Confetti', () => {
  it('shows nothing without motion', () => {
    const { container } = render(<Confetti />)
    expect(container).toBeEmptyDOMElement()
  })

  it('bursts the given number of hidden bits with motion', () => {
    setReducedMotion(false)
    const { container } = render(<Confetti pieces={6} />)
    const burst = container.querySelector('.confetti')
    expect(burst).toHaveAttribute('aria-hidden', 'true')
    expect(burst!.querySelectorAll('i')).toHaveLength(6)
  })
})
