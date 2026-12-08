import { fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { afterEach, beforeAll, describe, expect, it, vi } from 'vitest'
import App from './App'
import { answerJobs, job, json, verification } from '../shared/api/fakeServer'

// the app loads the batch and review chunks lazily; load them once up front so no test pays for it
beforeAll(() => Promise.all([import('../features/batch'), import('../features/review/page')]), 20000)

afterEach(() => {
  vi.restoreAllMocks()
  window.location.hash = ''
})

const check = (decision: 'pass' | 'review', kept: number) =>
  verification({ decision, reasons: decision === 'pass' ? [] : ['lost 1 of 2 labels'], kept, kept_rate: kept / 2 })

const photo = (name: string) => new File(['x'], name, { type: 'image/jpeg', lastModified: 1 })

async function openBatch() {
  render(<App />)
  await userEvent.click(screen.getByRole('button', { name: 'Batch' }))
  // the batch view loads on its first visit; the first import of its chunk can be slow
  await screen.findByRole('region', { name: 'Batch run' }, { timeout: 5000 })
  expect(window.location.hash).toBe('#/batch')
}

// whole-app journeys through a batch: slower than unit tests when the suite runs in parallel
describe('Batch mode', { timeout: 15000 }, () => {
  it('makes every photo in one weather and estimates the run', async () => {
    await openBatch()
    expect(screen.getByRole('button', { name: 'Generate' })).toBeDisabled()
    await userEvent.upload(screen.getByLabelText('Photos'), [photo('a.jpg'), photo('b.jpg'), photo('c.jpg')])
    const run = screen.getByRole('region', { name: 'Batch run' })
    expect(screen.getByRole('button', { name: 'Generate 3 images' })).toBeEnabled() // one output per photo
    expect(run).toHaveTextContent('≈ 9 s') // 3 s per preview image
    expect(screen.getByRole('radio', { name: 'Rainy' })).toBeChecked() // the same card as single
    await userEvent.click(screen.getByRole('radio', { name: 'Clear' }))
    // the photo's time is detected, so clear by day may still change a night photo
    expect(run).toHaveTextContent('Clear by day only changes photos taken at dusk or night')
    await userEvent.selectOptions(
      within(screen.getByRole('complementary', { name: 'Batch settings' })).getByLabelText('Photo taken at'),
      'Day',
    )
    expect(run).toHaveTextContent('Clear by day changes nothing')
    await userEvent.click(screen.getByRole('radio', { name: 'Night' }))
    expect(run).not.toHaveTextContent('Clear by day')
    expect(screen.getByRole('button', { name: 'Generate 3 images' })).toBeEnabled()
  })

  it('sends each photo with its own labels and lists the checks', async () => {
    const fetchMock = answerJobs(
      (form) => {
        const name = (form.get('image') as File).name
        return { image: 'AAAA', meta: {}, verification: check(name === 'a.jpg' ? 'pass' : 'review', name === 'a.jpg' ? 2 : 1) }
      },
      { elapsed_s: 2 },
    )
    await openBatch()
    await userEvent.upload(screen.getByLabelText('Photos'), [photo('a.jpg'), photo('b.jpg')])
    const labels = JSON.stringify([{ name: 'a.jpg', labels: [{ category: 'car', box2d: { x1: 1, y1: 2, x2: 30, y2: 40 } }] }])
    await userEvent.upload(within(screen.getByRole('region', { name: 'Photos and labels' })).getByLabelText('Labels file'), new File([labels], 'labels.json', { type: 'application/json' }))
    expect(screen.getByRole('region', { name: 'Photos and labels' })).toHaveTextContent('1 of 2 photos matched')
    await userEvent.click(screen.getByRole('radio', { name: 'Night' }))
    await userEvent.click(screen.getByRole('button', { name: 'Generate 2 images' }))

    await screen.findByRole('button', { name: 'New batch' })
    expect(fetchMock).toHaveBeenCalledTimes(2)
    const sent = fetchMock.mock.calls.map(([, init]) => init?.body as FormData)
    const forA = sent.find((f) => (f.get('image') as File).name === 'a.jpg')!
    expect(JSON.parse(forA.get('boxes') as string)).toEqual([{ box: [1, 2, 30, 40], category: 'car' }])
    expect(forA.get('precipitation')).toBe('85')
    expect(forA.get('sun_altitude_angle')).toBe('-25')
    expect(screen.getByRole('region', { name: 'Batch progress' })).toHaveTextContent('Rainy · Night')

    const summary = screen.getByRole('region', { name: 'Results so far' })
    expect(summary).toHaveTextContent(/1\s*Pass/)
    expect(summary).toHaveTextContent(/1\s*Review/)
    const queue = screen.getByRole('region', { name: 'Queue' })
    expect(within(queue).getAllByRole('row')).toHaveLength(3) // header + 2
    expect(within(queue).getByText('no labels')).toBeInTheDocument()

    await userEvent.click(within(queue).getByRole('button', { name: 'Review (1)' }))
    expect(within(queue).getAllByRole('row')).toHaveLength(2)
    await userEvent.click(within(queue).getByRole('button', { name: 'b' }))
    const dialog = screen.getByRole('dialog')
    expect(within(dialog).getByRole('region', { name: 'Label check' })).toHaveTextContent('lost 1 of 2 labels')
    expect(window.location.hash).toBe('#/batch/1%3Arain_night') // the open item is in the URL
    await userEvent.keyboard('{Escape}')
    await waitFor(() => expect(screen.queryByRole('dialog')).not.toBeInTheDocument())
    expect(window.location.hash).toBe('#/batch')

    // finished images went to the review queue; only the one the check did not pass waits there
    expect(screen.getByRole('link', { name: /Review queue/ })).toHaveTextContent('1')
    await userEvent.click(screen.getByRole('button', { name: 'Open review queue' }))
    expect(window.location.hash).toBe('#/review')
    expect(await screen.findByRole('region', { name: 'Image under review' })).toHaveTextContent('b · Rainy · Night')

    // the item shown is in the URL, and coming back to the queue shows it again
    await userEvent.click(screen.getByRole('button', { name: '+ Passed' }))
    await userEvent.click(screen.getByRole('button', { name: /^aRainy/ }))
    expect(window.location.hash).toMatch(/^#\/review\/.+/)
    const itemUrl = window.location.hash
    expect(screen.getByRole('region', { name: 'Image under review' })).toHaveTextContent('a · Rainy · Night')
    await userEvent.click(screen.getByRole('link', { name: 'Batch' }))
    await userEvent.click(screen.getByRole('link', { name: /Review queue/ }))
    expect(screen.getByRole('region', { name: 'Image under review' })).toHaveTextContent('a · Rainy · Night')
    expect(itemUrl).not.toBe('#/review')
  })

  it('takes labels JSON pasted instead of a file', async () => {
    const fetchMock = answerJobs({ image: 'AAAA', meta: {}, verification: check('pass', 1) }, { elapsed_s: 2 })
    await openBatch()
    await userEvent.upload(screen.getByLabelText('Photos'), [photo('a.jpg'), photo('b.jpg')])
    const card = screen.getByRole('region', { name: 'Photos and labels' })
    await userEvent.click(within(card).getByText('Paste labels JSON instead'))
    fireEvent.change(within(card).getByLabelText('Labels JSON'), { target: { value: '[{"name": "b.jpg"' } })
    expect(within(card).getByRole('alert')).toBeInTheDocument()
    // bad pasted labels block the run instead of quietly sending no labels
    expect(screen.getByRole('button', { name: 'Generate 2 images' })).toBeDisabled()
    const labels = JSON.stringify([{ name: 'b.jpg', labels: [{ category: 'car', box2d: { x1: 1, y1: 2, x2: 30, y2: 40 } }] }])
    fireEvent.change(within(card).getByLabelText('Labels JSON'), { target: { value: labels } })
    expect(card).toHaveTextContent('1 of 2 photos matched (pasted)')
    await userEvent.click(screen.getByRole('button', { name: 'Generate 2 images' }))
    await screen.findByRole('button', { name: 'New batch' })
    const forB = fetchMock.mock.calls
      .map(([, init]) => init?.body as FormData)
      .find((f) => (f.get('image') as File).name === 'b.jpg')!
    expect(JSON.parse(forB.get('boxes') as string)).toEqual([{ box: [1, 2, 30, 40], category: 'car' }])
  })

  it('adds photos to the batch and removes them', async () => {
    await openBatch()
    await userEvent.upload(screen.getByLabelText('Photos'), [photo('a.jpg'), photo('b.jpg')])
    const card = screen.getByRole('region', { name: 'Photos and labels' })
    // the add tile appends; a photo already in the batch is skipped
    await userEvent.upload(screen.getByLabelText('Photos'), [photo('c.jpg'), photo('a.jpg')])
    expect(within(card).getAllByRole('listitem').filter((li) => li.classList.contains('photo-thumb'))).toHaveLength(3)
    expect(card).toHaveTextContent('Left out: 1 already in the batch.')
    expect(screen.getByRole('button', { name: 'Generate 3 images' })).toBeEnabled()
    await userEvent.click(within(card).getByRole('button', { name: 'Remove b.jpg' }))
    expect(within(card).queryByText('b')).not.toBeInTheDocument()
    expect(screen.getByRole('button', { name: 'Generate 2 images' })).toBeEnabled()
    await userEvent.click(within(card).getByRole('button', { name: 'Remove all' }))
    expect(within(card).getByText('Drop clear-day photos here')).toBeInTheDocument()
    expect(screen.getByRole('button', { name: 'Generate' })).toBeDisabled()
  })

  it('keeps going after a failed image', async () => {
    let calls = 0
    vi.spyOn(globalThis, 'fetch').mockImplementation(async () =>
      ++calls === 1 ? json({ detail: 'GPU fell over' }, 500) : json(job({ elapsed_s: 2, result: { image: 'AAAA', meta: {} } }), 202),
    )
    await openBatch()
    await userEvent.upload(screen.getByLabelText('Photos'), [photo('a.jpg'), photo('b.jpg')])
    await userEvent.click(screen.getByRole('button', { name: 'Generate 2 images' }))
    await screen.findByRole('button', { name: 'New batch' })
    const queue = screen.getByRole('region', { name: 'Queue' })
    expect(within(queue).getByText('Failed')).toHaveAttribute('title', '500: GPU fell over')
    expect(within(queue).getByText('Not checked')).toBeInTheDocument()
  })
})
