import { render, screen } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { afterEach, describe, expect, it, vi } from 'vitest'
import App from './App'
import { parseBoxes } from './api'

afterEach(() => vi.restoreAllMocks())

describe('App', () => {
  it('disables Generate until an image is chosen', () => {
    render(<App />)
    expect(screen.getByRole('button', { name: 'Generate' })).toBeDisabled()
  })

  it('sends the sliders to the API and shows the result', async () => {
    URL.createObjectURL = vi.fn(() => 'blob:preview')
    URL.revokeObjectURL = vi.fn()
    const fetchMock = vi.spyOn(globalThis, 'fetch').mockResolvedValue(
      new Response(JSON.stringify({ image: 'AAAA', meta: { fog_density: 0 } }), { status: 200 }),
    )
    render(<App />)
    const file = new File(['x'], 'a.jpg', { type: 'image/jpeg' })
    await userEvent.upload(screen.getByLabelText('Image'), file)
    await userEvent.click(screen.getByRole('button', { name: 'Generate' }))

    const img = await screen.findByAltText('generated')
    expect(img).toHaveAttribute('src', 'data:image/jpeg;base64,AAAA')
    const body = fetchMock.mock.calls[0][1]?.body as FormData
    expect(body.get('sun_altitude_angle')).toBe('45')
    expect(body.get('use_diffusion')).toBe('false')
  })

  it('sends label boxes as JSON and rejects malformed ones', async () => {
    URL.createObjectURL = vi.fn(() => 'blob:preview')
    URL.revokeObjectURL = vi.fn()
    const fetchMock = vi.spyOn(globalThis, 'fetch').mockResolvedValue(
      new Response(JSON.stringify({ image: 'AAAA', meta: {} }), { status: 200 }),
    )
    render(<App />)
    await userEvent.upload(screen.getByLabelText('Image'), new File(['x'], 'a.jpg', { type: 'image/jpeg' }))
    await userEvent.click(screen.getByLabelText('Boxes'))
    await userEvent.paste('[[10, 20, 30, 40]]')
    await userEvent.click(screen.getByRole('button', { name: 'Generate' }))
    await screen.findByAltText('generated')
    const body = fetchMock.mock.calls[0][1]?.body as FormData
    expect(body.get('boxes')).toBe('[[10,20,30,40]]')

    expect(parseBoxes('')).toEqual([])
    expect(() => parseBoxes('[[1, 2, 3]]')).toThrow('4 numbers')
    expect(() => parseBoxes('nope')).toThrow('JSON')
    expect(() => parseBoxes('[[60, 20, 10, 40]]')).toThrow('x2 > x1')
  })

  it('shows the API error', async () => {
    URL.createObjectURL = vi.fn(() => 'blob:preview')
    URL.revokeObjectURL = vi.fn()
    vi.spyOn(globalThis, 'fetch').mockResolvedValue(
      new Response(JSON.stringify({ detail: 'diffusion needs a GPU' }), { status: 503 }),
    )
    render(<App />)
    await userEvent.upload(screen.getByLabelText('Image'), new File(['x'], 'a.jpg', { type: 'image/jpeg' }))
    await userEvent.click(screen.getByRole('button', { name: 'Generate' }))
    expect(await screen.findByRole('alert')).toHaveTextContent('503: diffusion needs a GPU')
  })
})
