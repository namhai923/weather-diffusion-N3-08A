import { fireEvent, render } from '@testing-library/react'
import { afterEach, describe, expect, it } from 'vitest'
import { setReducedMotion } from '../motion/testMotion'
import { DriftingClouds, Mascot, MascotLoader } from './Mascot'

afterEach(() => setReducedMotion(null))

const eyes = (c: HTMLElement) => c.querySelector('.mascot-eyes > g')!

describe('Mascot', () => {
  it('is a decorative cloud of the given size with blinking eyes', () => {
    const { container } = render(<Mascot size={128} />)
    const svg = container.querySelector('svg.mascot')!
    expect(svg).toHaveAttribute('aria-hidden', 'true')
    expect(svg).toHaveAttribute('width', '128')
    expect(svg).toHaveAttribute('height', '104')
    expect(container.querySelectorAll('.mascot-eyes circle')).toHaveLength(2)
  })

  it('looks at the pointer when watching and motion is allowed', () => {
    setReducedMotion(false)
    const { container } = render(<Mascot watch />)
    fireEvent.pointerMove(window, { clientX: 500, clientY: 0 })
    const look = eyes(container).getAttribute('transform')
    expect(look).toMatch(/^translate\(1\.\d+ -?\d/) // to the right
    fireEvent.pointerMove(window, { clientX: -500, clientY: 0 })
    expect(eyes(container).getAttribute('transform')).toMatch(/^translate\(-1\.\d+/) // to the left
  })

  it('keeps its eyes still without watch or with reduced motion', () => {
    setReducedMotion(false)
    const still = render(<Mascot />)
    fireEvent.pointerMove(window, { clientX: 500, clientY: 0 })
    expect(eyes(still.container)).not.toHaveAttribute('transform')
    still.unmount()
    setReducedMotion(true)
    const reduced = render(<Mascot watch />)
    fireEvent.pointerMove(window, { clientX: 500, clientY: 0 })
    expect(eyes(reduced.container)).not.toHaveAttribute('transform')
  })

  it('can hold a clipboard, still watching', () => {
    setReducedMotion(false)
    const { container } = render(<Mascot size={184} watch clipboard />)
    expect(container.querySelector('.mascot-pencil')).toBeInTheDocument()
    expect(container.querySelector('svg.mascot')).toHaveAttribute('height', '124')
    fireEvent.pointerMove(window, { clientX: 500, clientY: 0 })
    expect(eyes(container)).toHaveAttribute('transform')
  })

  it('stops watching once gone', () => {
    setReducedMotion(false)
    const { container, unmount } = render(<Mascot watch />)
    const look = eyes(container)
    unmount()
    fireEvent.pointerMove(window, { clientX: 500, clientY: 0 })
    expect(look).not.toHaveAttribute('transform')
  })
})

describe('MascotLoader', () => {
  it('is a hidden box of the given size: the cloud and four weathers taking turns', () => {
    const { container } = render(<MascotLoader size={64} />)
    const box = container.querySelector('.mascot-loader') as HTMLElement
    expect(box).toHaveAttribute('aria-hidden', 'true')
    expect(box.style.width).toBe('64px')
    expect(box.style.height).toBe('64px')
    expect(box.querySelectorAll('.loader-acc')).toHaveLength(4)
    expect(box.querySelectorAll('.loader-cloud .mascot-eyes')).toHaveLength(1)
  })
})

describe('DriftingClouds', () => {
  it('draws two hidden clouds', () => {
    const { container } = render(<DriftingClouds />)
    const layer = container.querySelector('.drift-clouds')!
    expect(layer).toHaveAttribute('aria-hidden', 'true')
    expect(layer.querySelectorAll('svg')).toHaveLength(2)
  })
})

describe('Mascot grin', () => {
  it('smiles wider with grin', () => {
    const mouth = (c: HTMLElement) => c.querySelector('.mascot-mouth')!.getAttribute('d')
    const calm = render(<Mascot />)
    const grin = render(<Mascot grin />)
    expect(mouth(grin.container)).not.toBe(mouth(calm.container))
  })
})
