import { fireEvent, render, screen } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { afterEach, describe, expect, it, vi } from 'vitest'
import App from './App'
import { parseBoxes } from './api'

afterEach(() => vi.restoreAllMocks())

const carLabel = '[{"box":[10,20,30,40],"category":"car"}]'

async function pasteCarLabel() {
  await userEvent.click(screen.getByLabelText('Boxes'))
  await userEvent.paste(carLabel)
}

function loadImage(alt: string) {
  const image = screen.getByAltText(alt)
  Object.defineProperties(image, { naturalWidth: { value: 320 }, naturalHeight: { value: 180 } })
  fireEvent.load(image)
  return image.closest('figure')
}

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
    expect(body.get('verify')).toBe('false')
    expect(body.has('boxes')).toBe(false)
    expect(loadImage('generated')?.querySelector('svg')).toBeNull()
    expect(screen.queryByRole('link', { name: 'Download labels' })).not.toBeInTheDocument()
    expect(screen.queryByRole('region', { name: 'Verification' })).not.toBeInTheDocument()
  })

  it('shows the original labels on both images and exports the supplied JSON', async () => {
    URL.createObjectURL = vi.fn((file: Blob) => `blob:${(file as File).name}`)
    URL.revokeObjectURL = vi.fn()
    const fetchMock = vi.spyOn(globalThis, 'fetch').mockResolvedValue(
      new Response(JSON.stringify({ image: 'AAAA', meta: {} }), { status: 200 }),
    )
    render(<App />)
    await userEvent.upload(screen.getByLabelText('Image'), new File(['x'], 'a.jpg', { type: 'image/jpeg' }))
    await pasteCarLabel()
    expect(loadImage('original')?.querySelector('text')).toHaveTextContent('car')
    await userEvent.click(screen.getByRole('button', { name: 'Generate' }))
    await screen.findByAltText('generated')

    const rectangle = loadImage('generated')?.querySelector('rect')
    expect(rectangle).toHaveAttribute('x', '10')
    expect(rectangle).toHaveAttribute('y', '20')
    expect(rectangle).toHaveAttribute('width', '20')
    expect(rectangle).toHaveAttribute('height', '20')
    const request = fetchMock.mock.calls[0][1]?.body as FormData
    expect(request.get('boxes')).toBe(carLabel)
    expect(request.get('verify')).toBe('false')
    expect(screen.getByRole('link', { name: 'Download image' })).toHaveAttribute('download', 'a-weather.jpg')
    const download = screen.getByRole('link', { name: 'Download labels' })
    expect(download).toHaveAttribute('download', 'a-weather.boxes.json')
    expect(download).toHaveAttribute('href', `data:application/json;charset=utf-8,${encodeURIComponent(carLabel)}`)

    await userEvent.upload(screen.getByLabelText('Image'), new File(['y'], 'b.jpg', { type: 'image/jpeg' }))
    expect(screen.getByLabelText('Boxes')).toHaveValue('')
    expect(screen.queryByAltText('generated')).not.toBeInTheDocument()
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
      invented: 1,
      layout_ssim: 0.8,
      weather_agreement: 0.9,
      weather_ok: true,
      target_text: 'a photo of a street at night',
      objects: [],
      invented_objects: [{ box: [60, 60, 80, 80], label: 'bus', score: 0.95 }],
    }
    const fetchMock = vi.spyOn(globalThis, 'fetch').mockResolvedValue(
      new Response(JSON.stringify({ image: 'AAAA', meta: {}, verification }), { status: 200 }),
    )
    render(<App />)
    await userEvent.upload(screen.getByLabelText('Image'), new File(['x'], 'a.jpg', { type: 'image/jpeg' }))
    await pasteCarLabel()
    await userEvent.click(screen.getByRole('checkbox', { name: 'Check supplied labels with YOLO' }))
    await userEvent.click(screen.getByRole('button', { name: 'Generate' }))
    const panel = await screen.findByRole('region', { name: 'Verification' })
    expect(panel).toHaveTextContent('Rejected')
    expect(panel).toHaveTextContent('1 of 2 labeled objects kept')
    expect(panel).toHaveTextContent('large car lost (box 0)')
    expect(panel).toHaveTextContent('YOLO flagged 1 additional detection')
    expect(loadImage('generated')?.querySelectorAll('rect')).toHaveLength(1)
    const request = fetchMock.mock.calls[0][1]?.body as FormData
    expect(request.get('verify')).toBe('true')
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
    await pasteCarLabel()
    await userEvent.click(screen.getByRole('checkbox', { name: 'Check supplied labels with YOLO' }))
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
