import { fireEvent, screen, waitFor, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { afterEach, beforeAll, describe, expect, it, vi } from 'vitest'
import { type JobStep, type SourceLook } from '../shared/api/client'
import { answerJobs, job, json, verification } from '../shared/api/fakeServer'
import { parseBoxes } from '../shared/lib/labels'
import { renderApp } from './renderApp'

// Whole-app journeys through the single image view: photo, labels, weather, run, result, check.

// batch and review load lazily; load them once up front so no test waits for the first import
beforeAll(() => Promise.all([import('../features/batch'), import('../features/review/page')]), 20000)

afterEach(() => {
  vi.restoreAllMocks()
  window.history.replaceState(null, '', '/app') // a toast action may have moved to another view
})

describe('Single image', () => {
  it('disables Generate until an image is chosen', async () => {
    await renderApp()
    expect(screen.getByRole('button', { name: 'Generate' })).toBeDisabled()
  })

  it('sends the sliders to the API and shows the result', async () => {
    URL.createObjectURL = vi.fn(() => 'blob:preview')
    URL.revokeObjectURL = vi.fn()
    const fetchMock = answerJobs({ image: 'AAAA', meta: { fog_density: 0 } })
    await renderApp()
    const file = new File(['x'], 'a.jpg', { type: 'image/jpeg' })
    await userEvent.upload(screen.getByLabelText('Photo'), file)
    await userEvent.click(screen.getByRole('button', { name: 'Generate' }))

    const img = await screen.findByAltText('generated')
    expect(img).toHaveAttribute('src', 'data:image/jpeg;base64,AAAA')
    expect(within(screen.getByRole('region', { name: 'Result' })).getByAltText('generated')).toBe(img)
    const body = fetchMock.mock.calls[0][1]?.body as FormData
    expect(body.get('sun_altitude_angle')).toBe('45')
    expect(body.get('use_diffusion')).toBe('false')
  })

  it('picks the time of day instead of a sun angle', async () => {
    URL.createObjectURL = vi.fn(() => 'blob:preview')
    URL.revokeObjectURL = vi.fn()
    const fetchMock = answerJobs({ image: 'AAAA', meta: {} })
    await renderApp()
    expect(screen.getByRole('radio', { name: 'Day' })).toBeChecked()
    expect(screen.queryByLabelText(/Sun (altitude|azimuth)/)).not.toBeInTheDocument()
    await userEvent.click(screen.getByRole('radio', { name: 'Golden hour' }))
    await userEvent.upload(screen.getByLabelText('Photo'), new File(['x'], 'a.jpg', { type: 'image/jpeg' }))
    await userEvent.click(screen.getByRole('button', { name: 'Generate' }))
    await screen.findByAltText('generated')
    const body = fetchMock.mock.calls[0][1]?.body as FormData
    expect(body.get('sun_altitude_angle')).toBe('8')
    expect(body.has('sun_azimuth_angle')).toBe(false) // the generator ignores it; the server defaults it to 0
  })

  it('sends label boxes as JSON and rejects malformed ones', async () => {
    URL.createObjectURL = vi.fn(() => 'blob:preview')
    URL.revokeObjectURL = vi.fn()
    const fetchMock = answerJobs({ image: 'AAAA', meta: {} })
    await renderApp()
    await userEvent.upload(screen.getByLabelText('Photo'), new File(['x'], 'a.jpg', { type: 'image/jpeg' }))
    await userEvent.click(screen.getByRole('button', { name: 'Labels' }))
    expect(screen.getByRole('textbox', { name: 'Labels' })).toHaveFocus()
    await userEvent.paste('[[10, 20, 30, 40]]')
    await userEvent.click(screen.getByRole('button', { name: 'Generate' }))
    await screen.findByAltText('generated')
    const body = fetchMock.mock.calls[0][1]?.body as FormData
    expect(body.get('boxes')).toBe('[{"box":[10,20,30,40]}]')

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
    const check = verification({
      decision: 'reject',
      reasons: ['1 of 2 labeled objects kept (0.50 < 0.70); 1 lost', 'large car lost (box 0)'],
      kept: 1,
      kept_rate: 0.5,
      large_lost: 1,
      target_text: 'a photo of a street at night',
    })
    answerJobs({ image: 'AAAA', meta: {}, verification: check })
    await renderApp()
    await userEvent.upload(screen.getByLabelText('Photo'), new File(['x'], 'a.jpg', { type: 'image/jpeg' }))
    await userEvent.click(screen.getByRole('button', { name: 'Generate' }))
    const panel = await screen.findByRole('region', { name: 'Label check' })
    expect(panel).toHaveTextContent('Reject')
    expect(panel).toHaveTextContent('1 of 2 matched')
    // the scores sit behind the ⓘ
    await userEvent.hover(within(panel).getByRole('button', { name: 'About this check' }))
    expect(within(panel).getByRole('tooltip')).toHaveTextContent(/Layout\s*\d/)
    expect(screen.getByAltText('generated')).toBeInTheDocument() // image shown anyway
  })

  it('says why there is no verification', async () => {
    URL.createObjectURL = vi.fn(() => 'blob:preview')
    URL.revokeObjectURL = vi.fn()
    answerJobs({
          image: 'AAAA',
          meta: {},
          verification: null,
          verification_error: "check unavailable: ImportError: No module named 'ultralytics'",
        })
    await renderApp()
    await userEvent.upload(screen.getByLabelText('Photo'), new File(['x'], 'a.jpg', { type: 'image/jpeg' }))
    await userEvent.click(screen.getByRole('button', { name: 'Generate' }))
    const panel = await screen.findByRole('region', { name: 'Label check' })
    expect(panel).toHaveTextContent('Not checked')
    expect(panel).toHaveTextContent('check unavailable: ImportError')
  })

  it('shows the API error', async () => {
    URL.createObjectURL = vi.fn(() => 'blob:preview')
    URL.revokeObjectURL = vi.fn()
    vi.spyOn(globalThis, 'fetch').mockImplementation(async () => json({ detail: 'diffusion needs a GPU' }, 503))
    await renderApp()
    await userEvent.upload(screen.getByLabelText('Photo'), new File(['x'], 'a.jpg', { type: 'image/jpeg' }))
    await userEvent.click(screen.getByRole('button', { name: 'Generate' }))
    expect(await screen.findByRole('alert')).toHaveTextContent('503: diffusion needs a GPU')
  })

  it('picks the weather and the time of day separately', async () => {
    await renderApp()
    expect(screen.getByRole('radio', { name: 'Rainy' })).toBeChecked() // the default
    expect(screen.getByRole('radio', { name: 'Day' })).toBeChecked()
    await userEvent.click(screen.getByRole('radio', { name: 'Night' }))
    // the time does not touch the weather
    expect(screen.getByRole('radio', { name: 'Rainy' })).toBeChecked()
    const settings = within(screen.getByRole('complementary', { name: 'Settings for this run' }))
    expect(settings.getByLabelText('Precipitation')).toHaveValue('85')
    await userEvent.click(screen.getByRole('radio', { name: 'Foggy' }))
    // nor the weather the time
    expect(screen.getByRole('radio', { name: 'Night' })).toBeChecked()
    expect(settings.getByLabelText('Precipitation')).toHaveValue('0')
    expect(settings.getByLabelText('Fog density')).toHaveValue('80')
    // a fine-tuned weather is no preset any more
    fireEvent.change(settings.getByLabelText('Fog density'), { target: { value: '50' } })
    expect(screen.getByRole('radio', { name: 'Foggy' })).not.toBeChecked()
    expect(screen.getByText('custom')).toBeInTheDocument()
  })

  it('takes the labels for the photo from a BDD labels file', async () => {
    URL.createObjectURL = vi.fn(() => 'blob:preview')
    URL.revokeObjectURL = vi.fn()
    const fetchMock = answerJobs({ image: 'AAAA', meta: {} })
    await renderApp()
    const bdd = JSON.stringify([
      { name: 'a.jpg', labels: [{ category: 'car', box2d: { x1: 1, y1: 2, x2: 30, y2: 40 } }] },
      { name: 'other.jpg', labels: [] },
    ])
    await userEvent.upload(screen.getByLabelText('Labels file for this photo'), new File([bdd], 'labels.json', { type: 'application/json' }))
    await userEvent.upload(screen.getByLabelText('Photo'), new File(['x'], 'a.jpg', { type: 'image/jpeg' }))
    expect(await screen.findByRole('button', { name: 'Labels 1' })).toBeInTheDocument()
    await userEvent.click(screen.getByRole('button', { name: 'Generate' }))
    await screen.findByAltText('generated')
    const body = fetchMock.mock.calls[0][1]?.body as FormData
    expect(JSON.parse(body.get('boxes') as string)).toEqual([{ box: [1, 2, 30, 40], category: 'car' }])
  })

  it('takes a photo dropped on the photo card', async () => {
    URL.createObjectURL = vi.fn(() => 'blob:dropped')
    URL.revokeObjectURL = vi.fn()
    await renderApp()
    const photo = new File(['x'], 'dropped.jpg', { type: 'image/jpeg' })
    const card = screen.getByRole('region', { name: 'Before & after' })
    const dataTransfer = { files: [photo], types: ['Files'], dropEffect: 'none' }
    fireEvent.dragOver(card, { dataTransfer })
    expect(card).toHaveClass('dragging')
    // the empty Before zone wakes up instead of a cover over the card
    expect(within(card).getByText('Let go to add it').closest('.drop-zone')).toHaveClass('over')
    expect(card.querySelector('.drop-hint')).toBeNull()
    fireEvent.drop(card, { dataTransfer })
    expect(within(card).queryByText('Let go to add it')).toBeNull()
    expect(screen.getByAltText('original')).toHaveAttribute('src', 'blob:dropped')
    expect(screen.getByText(/dropped\.jpg/)).toBeInTheDocument()
    expect(screen.getByRole('button', { name: 'Generate' })).toBeEnabled()
  })

  it('shows the weather spinner while generating', async () => {
    URL.createObjectURL = vi.fn(() => 'blob:preview')
    URL.revokeObjectURL = vi.fn()
    let reply: (r: Response) => void = () => {}
    vi.spyOn(globalThis, 'fetch').mockReturnValue(new Promise((resolve) => (reply = resolve)))
    await renderApp()
    await userEvent.upload(screen.getByLabelText('Photo'), new File(['x'], 'a.jpg', { type: 'image/jpeg' }))
    await userEvent.click(screen.getByRole('radio', { name: 'Rainy' }))
    await userEvent.click(screen.getByRole('button', { name: 'Generate' }))
    // the spinner sits in the After frame until the server answers with its steps
    expect(screen.getByRole('region', { name: 'Result' })).toHaveTextContent('After · Making it rain…')
    expect(screen.getByRole('status')).toHaveTextContent('The server is waking up')
    // the tab says it is working
    expect(screen.getByRole('link', { name: /Generate/ })).toHaveTextContent('Starting')
    expect(screen.queryByRole('region', { name: /Depth map/ })).not.toBeInTheDocument()
    reply(json(job({ result: { image: 'AAAA', meta: {} }, steps: [{ id: 'depth', label: 'Depth map', state: 'done', seconds: 0.5 }] }), 202))
    await screen.findByAltText('generated')
    expect(screen.queryByRole('status')).not.toBeInTheDocument()
    expect(screen.getByText('How it was made')).toBeInTheDocument()
  })

  it('shows the photo time under the photo and picks a new random seed in the run card', async () => {
    URL.createObjectURL = vi.fn(() => 'blob:preview')
    URL.revokeObjectURL = vi.fn()
    const fetchMock = answerJobs({ image: 'AAAA', meta: {} })
    await renderApp()
    const photoCard = screen.getByRole('region', { name: 'Before & after' })
    expect(within(photoCard).queryByRole('button', { name: /taken at/i })).not.toBeInTheDocument() // no photo yet
    await userEvent.upload(screen.getByLabelText('Photo'), new File(['x'], 'a.jpg', { type: 'image/jpeg' }))
    await userEvent.click(within(photoCard).getByRole('button', { name: /taken at/i }))
    await userEvent.click(within(photoCard).getByRole('menuitemradio', { name: 'Day' }))
    const run = screen.getByRole('region', { name: 'Run' })
    vi.spyOn(Math, 'random').mockReturnValue(0.123456)
    await userEvent.click(within(run).getByRole('button', { name: 'New random seed' }))
    expect(within(run).getByLabelText('Seed')).toHaveValue(123456)
    await userEvent.click(screen.getByRole('button', { name: 'Generate' }))
    await screen.findByAltText('generated')
    const body = fetchMock.mock.calls[0][1]?.body as FormData
    expect(body.get('seed')).toBe('123456')
    expect(body.get('source_timeofday')).toBe('daytime')
  })

  it('tries the next seed with the same settings', async () => {
    URL.createObjectURL = vi.fn(() => 'blob:preview')
    URL.revokeObjectURL = vi.fn()
    const fetchMock = answerJobs({ image: 'AAAA', meta: {} })
    await renderApp()
    await userEvent.upload(screen.getByLabelText('Photo'), new File(['x'], 'a.jpg', { type: 'image/jpeg' }))
    await userEvent.click(screen.getByRole('button', { name: 'Generate' }))
    await userEvent.click(await screen.findByRole('button', { name: 'Try another seed' }))
    await waitFor(() => expect(fetchMock).toHaveBeenCalledTimes(2))
    const body = fetchMock.mock.calls[1][1]?.body as FormData
    expect(body.get('seed')).toBe('43')
  })

  it('shows each pipeline step while the job runs', async () => {
    URL.createObjectURL = vi.fn(() => 'blob:preview')
    URL.revokeObjectURL = vi.fn()
    const step = (id: JobStep['id'], label: string, state: JobStep['state']) => ({ id, label, state, seconds: null })
    const running = job({
      status: 'running',
      mode: 'diffusion',
      eta_s: 6.2,
      elapsed_s: 9,
      diffusion: { step: 12, steps: 30 },
      steps: [
        step('depth', 'Depth map', 'done'),
        step('scene', 'Scene', 'done'),
        step('controls', 'Canny edges', 'done'),
        step('prompt', 'Prompt', 'done'),
        step('diffusion', 'Diffusion', 'running'),
        step('physics', 'Weather on top', 'waiting'),
        step('check', 'Label check', 'waiting'),
      ],
      artifacts: {
        depth: 'AAAA',
        segmentation: 'BBBB',
        canny: 'AAAA',
        prompt: { text: 'heavy rain, wet road', negative: '', dropped: ['film grain'], strength: 0.55, scales: [0.72, 0.78] },
      },
    })
    let finish: (r: Response) => void = () => {}
    vi.spyOn(globalThis, 'fetch').mockImplementation(async (input) =>
      String(input).endsWith('/api/jobs') ? json(running, 202) : new Promise<Response>((resolve) => (finish = resolve)),
    )
    await renderApp()
    await userEvent.upload(screen.getByLabelText('Photo'), new File(['x'], 'a.jpg', { type: 'image/jpeg' }))
    await userEvent.click(screen.getByRole('button', { name: 'Generate' }))

    expect(await screen.findByRole('region', { name: 'Diffusion, running' })).toHaveTextContent('12 of 30 steps')
    expect(screen.getByRole('region', { name: 'Depth map, done' })).toBeInTheDocument()
    expect(screen.getByAltText('Canny edge map')).toHaveAttribute('src', 'data:image/jpeg;base64,AAAA')
    expect(screen.getByRole('list', { name: 'Prompt phrases' })).toHaveTextContent('heavy rain')
    expect(screen.getByText('film grain')).toHaveClass('dropped')
    expect(screen.getByRole('region', { name: 'Progress' })).toHaveTextContent('≈ 6 s left')
    expect(screen.getByAltText(/What segmentation found/)).toHaveAttribute('src', 'data:image/jpeg;base64,BBBB')
    // one small spinner, in the running step, instead of the overlay over everything
    const spinner = screen.getByRole('status')
    expect(within(screen.getByRole('region', { name: 'Diffusion, running' })).getByRole('status')).toBe(spinner)
    expect(spinner).toHaveTextContent('Starting the model')

    // the finished steps stay under the result
    const steps = running.steps.map((s) => ({ ...s, state: 'done' as const }))
    const artifacts = { ...running.artifacts, physics: 'CCCC' }
    finish(json(job({ ...running, status: 'done', steps, artifacts, result: { image: 'AAAA', meta: {} } })))
    await screen.findByAltText('generated')
    expect(screen.getByText('How it was made')).toBeInTheDocument()
    expect(screen.getByAltText('The picture with the weather on')).toHaveAttribute('src', 'data:image/jpeg;base64,CCCC')
  })

  it('falls back to one request when the backend has no job API', async () => {
    URL.createObjectURL = vi.fn(() => 'blob:preview')
    URL.revokeObjectURL = vi.fn()
    let reply: (r: Response) => void = () => {}
    const fetchMock = vi.spyOn(globalThis, 'fetch').mockImplementation(async (input) =>
      String(input).endsWith('/api/jobs')
        ? json({ detail: 'Not Found' }, 404)
        : new Promise<Response>((resolve) => (reply = resolve)),
    )
    await renderApp()
    await userEvent.upload(screen.getByLabelText('Photo'), new File(['x'], 'a.jpg', { type: 'image/jpeg' }))
    await userEvent.click(screen.getByRole('button', { name: 'Generate' }))
    expect(await screen.findByRole('status')).toHaveTextContent('does not show its steps')
    reply(json({ image: 'AAAA', meta: {} }))
    await screen.findByAltText('generated')
    expect(String(fetchMock.mock.calls[1][0])).toMatch(/\/api\/generate$/)
    expect(screen.queryByText('How it was made')).not.toBeInTheDocument()
  })

  it('sends auto for the photo time and shows what the server detected', async () => {
    URL.createObjectURL = vi.fn(() => 'blob:preview')
    URL.revokeObjectURL = vi.fn()
    const source: SourceLook = {
      timeofday: 'night',
      weather: 'rainy',
      method: 'clip',
      timeofday_scores: { night: 0.9 },
      weather_scores: { rainy: 0.8 },
      error: null,
      not_clear: true,
      used_timeofday: 'night',
    }
    const fetchMock = answerJobs({ image: 'AAAA', meta: {}, source })
    await renderApp()
    await userEvent.upload(screen.getByLabelText('Photo'), new File(['x'], 'a.jpg', { type: 'image/jpeg' }))
    await userEvent.click(screen.getByRole('button', { name: 'Generate' }))
    await screen.findByAltText('generated')
    const card = screen.getByRole('region', { name: 'Before & after' })
    // no line for the photo's look: the picker says what was found, a tag says it is not clear
    expect(card).toHaveTextContent('Taken at Auto · night')
    const tag = within(card).getByRole('button', { name: '⚠ rainy photo' })
    await userEvent.hover(tag)
    expect(await screen.findByRole('tooltip')).toHaveTextContent('The rainy look may show twice.')
    const body = fetchMock.mock.calls[0][1]!.body as FormData
    expect(body.get('source_timeofday')).toBe('auto')
  })

  it('sends a single result to the review queue', async () => {
    URL.createObjectURL = vi.fn(() => 'blob:preview')
    URL.revokeObjectURL = vi.fn()
    answerJobs({ image: 'AAAA', meta: {} })
    await renderApp()
    await userEvent.upload(screen.getByLabelText('Photo'), new File(['x'], 'a.jpg', { type: 'image/jpeg' }))
    await userEvent.click(screen.getByRole('button', { name: 'Generate' }))
    await screen.findByAltText('generated')
    await userEvent.click(screen.getByRole('button', { name: 'Send to review' }))
    expect(screen.getByRole('button', { name: 'In the review queue' })).toBeDisabled()
    expect(screen.getByRole('link', { name: /Review queue/ })).toHaveTextContent('1')
    // a toast confirms it and leads there
    const note = await within(screen.getByRole('region', { name: 'Notifications' })).findByRole('status')
    expect(note).toHaveTextContent('Sent to review')
    expect(note).toHaveTextContent('a.jpg')
    await userEvent.click(within(note).getByRole('button', { name: 'Open review' }))
    expect(await screen.findByRole('region', { name: 'Image under review' }, { timeout: 5000 })).toBeInTheDocument()
  })

  it('says in a toast when a run ends while another tab is shown', async () => {
    URL.createObjectURL = vi.fn(() => 'blob:preview')
    URL.revokeObjectURL = vi.fn()
    // the server holds every answer until the other tab is shown
    let answer: () => void = () => {}
    const gate = new Promise<void>((resolve) => (answer = resolve))
    vi.spyOn(globalThis, 'fetch').mockImplementation(async () => {
      await gate
      return json(job({ result: { image: 'AAAA', meta: {} } }), 202)
    })
    await renderApp()
    await userEvent.upload(screen.getByLabelText('Photo'), new File(['x'], 'a.jpg', { type: 'image/jpeg' }))
    await userEvent.click(screen.getByRole('button', { name: 'Generate' }))
    await userEvent.click(within(screen.getByRole('navigation', { name: 'Main' })).getByRole('link', { name: /Batch/ }))
    expect(await screen.findByRole('heading', { name: 'Generate · batch' }, { timeout: 5000 })).toBeVisible()
    answer()
    const toasts = screen.getByRole('region', { name: 'Notifications' })
    await waitFor(() => expect(toasts).toHaveTextContent(/image is ready/), { timeout: 5000 })
    await userEvent.click(within(toasts).getByRole('button', { name: 'Show' }))
    expect(screen.getByRole('heading', { name: 'Generate' })).toBeVisible()
    expect(screen.getByAltText('generated')).toBeVisible()
  }, 15000)
})
