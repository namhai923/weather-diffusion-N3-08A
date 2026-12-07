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
    expect(parseBoxes('[{"box": [1, 2, 3, 4], "category": "car"}]')).toEqual([
      { box: [1, 2, 3, 4], category: 'car' },
    ])
    expect(() => parseBoxes('[{"box": [3, 2, 1, 4]}]')).toThrow('x2 > x1')
    expect(() => parseBoxes('[{"category": "car"}]')).toThrow('4 numbers')
  })

  it('shows the verification decision and its reasons', async () => {
    URL.createObjectURL = vi.fn(() => 'blob:preview')
    URL.revokeObjectURL = vi.fn()
    const verification = {
      label_source: 'labels',
      decision: 'reject',
      reasons: ['1 of 2 labeled objects kept (0.50 < 0.70); 1 lost', 'large car lost (box 0)'],
      gt_boxes: 2,
      checkable: 2,
      baseline: 2,
      kept: 1,
      kept_rate: 0.5,
      large_lost: 1,
      invented: 0,
      layout_ssim: 0.8,
      weather_agreement: 0.9,
      weather_ok: true,
      target_text: 'a photo of a street at night',
      objects: [],
      invented_objects: [],
    }
    vi.spyOn(globalThis, 'fetch').mockResolvedValue(
      new Response(JSON.stringify({ image: 'AAAA', meta: {}, verification }), { status: 200 }),
    )
    render(<App />)
    await userEvent.upload(screen.getByLabelText('Image'), new File(['x'], 'a.jpg', { type: 'image/jpeg' }))
    await userEvent.click(screen.getByRole('button', { name: 'Generate' }))
    const panel = await screen.findByRole('region', { name: 'Verification' })
    expect(panel).toHaveTextContent('Rejected')
    expect(panel).toHaveTextContent('1 of 2 labeled objects kept')
    expect(panel).toHaveTextContent('large car lost (box 0)')
    expect(screen.getByAltText('generated')).toBeInTheDocument() // image shown anyway
  })

  it('says why there is no verification', async () => {
    URL.createObjectURL = vi.fn(() => 'blob:preview')
    URL.revokeObjectURL = vi.fn()
    vi.spyOn(globalThis, 'fetch').mockResolvedValue(
      new Response(
        JSON.stringify({
          image: 'AAAA',
          meta: {},
          verification: null,
          verification_error: "check unavailable: ImportError: No module named 'ultralytics'",
        }),
        { status: 200 },
      ),
    )
    render(<App />)
    await userEvent.upload(screen.getByLabelText('Image'), new File(['x'], 'a.jpg', { type: 'image/jpeg' }))
    await userEvent.click(screen.getByRole('button', { name: 'Generate' }))
    const panel = await screen.findByRole('region', { name: 'Verification' })
    expect(panel).toHaveTextContent('Not checked: check unavailable')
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
