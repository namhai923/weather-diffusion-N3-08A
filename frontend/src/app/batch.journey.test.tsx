import { fireEvent, screen, waitFor, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { afterEach, beforeAll, describe, expect, it, vi } from 'vitest'
import { renderApp } from './renderApp'
import { answerJobs, job, json, verification } from '../shared/api/fakeServer'

// the app loads the batch and review chunks lazily; load them once up front so no test pays for it
beforeAll(() => Promise.all([import('../features/batch'), import('../features/review/page')]), 20000)

afterEach(() => {
  vi.restoreAllMocks()
  window.history.replaceState(null, '', '/app')
})

const check = (decision: 'pass' | 'review', kept: number) =>
  verification({ decision, reasons: decision === 'pass' ? [] : ['lost 1 of 2 labels'], kept, kept_rate: kept / 2 })

const photo = (name: string) => new File(['x'], name, { type: 'image/jpeg', lastModified: 1 })

async function openBatch() {
  await renderApp()
  await userEvent.click(screen.getByRole('button', { name: 'Batch' }))
  // the batch view loads on its first visit; the first import of its chunk can be slow
  await screen.findByRole('region', { name: 'Batch run' }, { timeout: 5000 })
  expect(window.location.pathname).toBe('/app/batch')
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
    const photos = screen.getByRole('region', { name: 'Photos & labels' })
    await userEvent.click(within(photos).getByRole('button', { name: /photos taken at/i }))
    await userEvent.click(within(photos).getByRole('menuitemradio', { name: 'Day' }))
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
      { elapsed_s: 2, steps: [{ id: 'depth', label: 'Depth map', state: 'done', seconds: 0.5 }] },
    )
    await openBatch()
    await userEvent.upload(screen.getByLabelText('Photos'), [photo('a.jpg'), photo('b.jpg')])
    const labels = JSON.stringify([{ name: 'a.jpg', labels: [{ category: 'car', box2d: { x1: 1, y1: 2, x2: 30, y2: 40 } }] }])
    await userEvent.upload(within(screen.getByRole('region', { name: 'Photos & labels' })).getByLabelText('Labels file'), new File([labels], 'labels.json', { type: 'application/json' }))
    expect(screen.getByRole('region', { name: 'Photos & labels' })).toHaveTextContent('1 of 2 photos matched')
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

    const progress = screen.getByRole('region', { name: 'Batch progress' })
    expect(progress).toHaveTextContent('All 2 done')
    const summary = within(progress).getByRole('group', { name: 'Results so far' })
    expect(summary).toHaveTextContent(/1\s*Pass/)
    expect(summary).toHaveTextContent(/1\s*Review/)
    expect(within(summary).getByRole('button', { name: /Reject/ })).toBeDisabled() // none to show
    const list = screen.getByRole('list', { name: 'Photos' })
    const names = () => within(list).getAllByRole('listitem').map((li) => within(li).getByRole('button').textContent)
    expect(names()).toEqual([expect.stringContaining('a'), expect.stringContaining('b')]) // in the order added
    expect(within(list).getAllByRole('listitem')).toHaveLength(2)
    expect(within(list).getAllByRole('listitem')[0]).toHaveClass('fresh') // just came back
    expect(within(list).getByText('no labels')).toBeInTheDocument()

    // a result tile filters the photos; pressed again (or "Show all") it shows them all
    await userEvent.click(within(summary).getByRole('button', { name: /Review/ }))
    expect(within(list).getAllByRole('listitem')).toHaveLength(1)
    await userEvent.click(screen.getByRole('button', { name: 'Show all' }))
    expect(within(list).getAllByRole('listitem')).toHaveLength(2)
    await userEvent.click(within(list).getByRole('button', { name: 'b' }))
    const dialog = screen.getByRole('dialog')
    const checkCard = within(dialog).getByRole('region', { name: 'Label check' })
    expect(checkCard).toHaveTextContent('Needs review')
    await userEvent.hover(within(checkCard).getByRole('button', { name: 'About this check' }))
    expect(within(checkCard).getByRole('tooltip')).toHaveTextContent(/Compared with\s*your labels/)
    // through the batch's images with the buttons or the arrow keys, round and round
    expect(within(dialog).getByText('2 of 2')).toBeInTheDocument()
    await userEvent.click(within(dialog).getByRole('button', { name: 'Next image' }))
    expect(await within(dialog).findByText('1 of 2')).toBeInTheDocument()
    await waitFor(() => expect(within(dialog).getByRole('region', { name: 'Label check' })).toHaveTextContent('Pass'))
    expect(window.location.pathname).toBe('/app/batch/0%3Arain_night')
    await userEvent.keyboard('{ArrowLeft}')
    expect(within(dialog).getByText('2 of 2')).toBeInTheDocument()
    await waitFor(() => expect(within(dialog).getByRole('link', { name: 'Download image' })).toHaveAttribute('download', expect.stringMatching(/^b_/)))
    // both pictures zoom together; a new image starts unzoomed
    await userEvent.click(within(dialog).getByRole('button', { name: 'Zoom in' }))
    expect(within(dialog).getByRole('button', { name: 'Fit the image' })).toHaveTextContent('150%')
    const layers = [...dialog.querySelectorAll<HTMLElement>('.zoom-layer')].map((l) => l.style.transform)
    expect(layers).toEqual([expect.stringContaining('scale(1.5)'), expect.stringContaining('scale(1.5)')])
    await userEvent.keyboard('{ArrowLeft}')
    await waitFor(() => expect(within(dialog).getByRole('button', { name: 'Fit the image' })).toHaveTextContent('100%'))
    await userEvent.keyboard('{ArrowRight}')
    // the item's steps, like a single image's
    expect(within(dialog).getByText('How it was made')).toBeInTheDocument()
    expect(await within(dialog).findByRole('region', { name: 'Depth map, done' })).toBeInTheDocument()
    expect(window.location.pathname).toBe('/app/batch/1%3Arain_night') // the open item is in the URL
    await userEvent.keyboard('{Escape}')
    await waitFor(() => expect(screen.queryByRole('dialog')).not.toBeInTheDocument())
    expect(window.location.pathname).toBe('/app/batch')

    // finished images went to the review queue; only the one the check did not pass waits there
    expect(screen.getByRole('link', { name: /Review queue/ })).toHaveTextContent('1')
    await userEvent.click(screen.getByRole('button', { name: 'Review 1 image' }))
    expect(window.location.pathname).toBe('/app/review')
    // the review view loads on its first visit; the batch view stays until it is ready
    expect(await screen.findByRole('region', { name: 'Current image' }, { timeout: 5000 })).toHaveTextContent('b · Rainy · Night')

    // the item shown is in the URL, and coming back to the queue shows it again
    await userEvent.click(screen.getByRole('button', { name: /passed the check$/ }))
    await userEvent.click(screen.getByRole('button', { name: /^a(all|\d)/ }))
    expect(window.location.pathname).toMatch(/^\/app\/review\/.+/)
    const itemUrl = window.location.pathname
    expect(screen.getByRole('region', { name: 'Current image' })).toHaveTextContent('a · Rainy · Night')
    await userEvent.click(screen.getByRole('link', { name: 'Batch' }))
    await userEvent.click(screen.getByRole('link', { name: /Review queue/ }))
    expect(screen.getByRole('region', { name: 'Current image' })).toHaveTextContent('a · Rainy · Night')
    expect(itemUrl).not.toBe('/app/review')
  })

  it('takes labels JSON pasted instead of a file', async () => {
    const fetchMock = answerJobs({ image: 'AAAA', meta: {}, verification: check('pass', 1) }, { elapsed_s: 2 })
    await openBatch()
    await userEvent.upload(screen.getByLabelText('Photos'), [photo('a.jpg'), photo('b.jpg')])
    const card = screen.getByRole('region', { name: 'Photos & labels' })
    await userEvent.click(within(card).getByRole('button', { name: 'Labels' }))
    fireEvent.change(within(card).getByRole('textbox', { name: 'Labels' }), { target: { value: '[{"name": "b.jpg"' } })
    expect(within(card).getByRole('alert')).toBeInTheDocument()
    // bad pasted labels block the run instead of quietly sending no labels
    expect(screen.getByRole('button', { name: 'Generate 2 images' })).toBeDisabled()
    const labels = JSON.stringify([{ name: 'b.jpg', labels: [{ category: 'car', box2d: { x1: 1, y1: 2, x2: 30, y2: 40 } }] }])
    fireEvent.change(within(card).getByRole('textbox', { name: 'Labels' }), { target: { value: labels } })
    expect(card).toHaveTextContent('1 of 2 photos matched')
    await userEvent.click(screen.getByRole('button', { name: 'Generate 2 images' }))
    await screen.findByRole('button', { name: 'New batch' })
    const forB = fetchMock.mock.calls
      .map(([, init]) => init?.body as FormData)
      .find((f) => (f.get('image') as File).name === 'b.jpg')!
    expect(JSON.parse(forB.get('boxes') as string)).toEqual([{ box: [1, 2, 30, 40], category: 'car' }])
  })

  it('adds photos to the batch and removes them', async () => {
    await openBatch()
    // a click anywhere on the drop zone opens the file picker, not only on its button
    const picker = vi.fn()
    screen.getByLabelText('Photos').addEventListener('click', picker)
    await userEvent.click(screen.getByText('Drop photos and labels'))
    expect(picker).toHaveBeenCalledTimes(1)
    await userEvent.upload(screen.getByLabelText('Photos'), [photo('a.jpg'), photo('b.jpg')])
    const card = screen.getByRole('region', { name: 'Photos & labels' })
    // with photos in, the big zone is gone: the grid's first tile is the one place to add more
    expect(within(card).queryByText('Drop photos and labels')).not.toBeInTheDocument()
    expect(within(within(card).getByRole('list', { name: 'Chosen photos' })).getAllByRole('listitem')[0]).toHaveTextContent('Add photos')
    // it appends; a photo already in the batch is skipped
    await userEvent.upload(screen.getByLabelText('Add photos'), [photo('c.jpg'), photo('a.jpg')])
    expect(within(card).getAllByRole('listitem').filter((li) => li.classList.contains('photo-thumb'))).toHaveLength(3)
    const note = await within(screen.getByRole('region', { name: 'Notifications' })).findByRole('status')
    expect(note).toHaveTextContent('Left out 1 photo')
    expect(note).toHaveTextContent('1 already in the batch.')
    expect(screen.getByRole('button', { name: 'Generate 3 images' })).toBeEnabled()
    await userEvent.click(within(card).getByRole('button', { name: 'Remove b.jpg' }))
    expect(within(card).queryByText('b')).not.toBeInTheDocument()
    expect(screen.getByRole('button', { name: 'Generate 2 images' })).toBeEnabled()
    await userEvent.click(within(card).getByRole('button', { name: 'Remove all' }))
    expect(within(card).queryByRole('list', { name: 'Chosen photos' })).not.toBeInTheDocument()
    expect(within(card).getByText('Drop photos and labels')).toBeInTheDocument()
    expect(screen.getByRole('button', { name: 'Generate' })).toBeDisabled()
    // files held over the card wake the drop zone
    const dataTransfer = { files: [photo('d.jpg')], types: ['Files'], dropEffect: 'none' }
    fireEvent.dragOver(card, { dataTransfer })
    expect(within(card).getByText('Let go to add them').closest('.drop-zone')).toHaveClass('over')
    fireEvent.drop(card, { dataTransfer })
    expect(within(card).queryByText('Let go to add them')).not.toBeInTheDocument()
    fireEvent.dragOver(card, { dataTransfer })
    expect(within(card).getByText('Let go to add')).toHaveClass('over')
    expect(within(card).getByRole('list', { name: 'Chosen photos' })).toBeInTheDocument()
  })

  it('pauses a running batch, takes a photo out, adds one and shows its status in the sidebar', async () => {
    vi.spyOn(globalThis, 'fetch').mockReturnValue(new Promise(() => {})) // the server never answers
    await openBatch()
    await userEvent.upload(screen.getByLabelText('Photos'), [photo('a.jpg'), photo('b.jpg'), photo('c.jpg')])
    await userEvent.click(screen.getByRole('button', { name: 'Generate 3 images' }))
    const nav = screen.getByRole('navigation', { name: 'Main' })
    expect(within(nav).getByRole('link', { name: /Batch/ })).toHaveTextContent('0 of 3')
    const remaining = screen.getByRole('list', { name: 'Photos' })
    expect(within(remaining).getAllByRole('listitem')).toHaveLength(4) // 3 photos + "Add photos"

    await userEvent.click(screen.getByRole('button', { name: 'Pause' }))
    expect(within(nav).getByRole('link', { name: /Batch/ })).toHaveTextContent('Paused')
    // two are already on the server; only the waiting one can be taken out
    expect(screen.queryByRole('button', { name: 'Take a out of the batch' })).not.toBeInTheDocument()
    await userEvent.click(screen.getByRole('button', { name: 'Take c out of the batch' }))
    expect(within(remaining).queryByText('c')).not.toBeInTheDocument()
    await userEvent.upload(screen.getByLabelText('Add photos to the batch'), [photo('d.jpg'), photo('a.jpg')])
    expect(within(remaining).getByText('d')).toBeInTheDocument()
    expect(screen.getByRole('region', { name: 'Notifications' })).toHaveTextContent('Left out 1 photo')
    expect(within(nav).getByRole('link', { name: /Batch/ })).toHaveTextContent('Paused')
    await userEvent.click(screen.getByRole('button', { name: 'Resume' }))
    expect(within(nav).getByRole('link', { name: /Batch/ })).toHaveTextContent('0 of 3')
  })

  it('says in a toast when the batch ends while another tab is shown', async () => {
    let answer: () => void = () => {}
    const gate = new Promise<void>((resolve) => (answer = resolve))
    vi.spyOn(globalThis, 'fetch').mockImplementation(async () => {
      await gate
      return json(job({ result: { image: 'AAAA', meta: {}, verification: verification({ decision: 'pass' }) } }), 202)
    })
    await openBatch()
    await userEvent.upload(screen.getByLabelText('Photos'), [photo('a.jpg'), photo('b.jpg')])
    await userEvent.click(screen.getByRole('button', { name: 'Generate 2 images' }))
    await userEvent.click(within(screen.getByRole('navigation', { name: 'Main' })).getByRole('link', { name: /Generate/ }))
    expect(screen.getByRole('heading', { name: 'Generate' })).toBeVisible()
    answer()
    const toasts = screen.getByRole('region', { name: 'Notifications' })
    await waitFor(() => expect(toasts).toHaveTextContent('Batch done: 2 images'), { timeout: 5000 })
    expect(toasts).toHaveTextContent('2 pass · 0 to review · 0 reject')
    await userEvent.click(within(toasts).getByRole('button', { name: 'Show' }))
    expect(window.location.pathname).toBe('/app/batch')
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
    const sheet = screen.getByRole('region', { name: 'Batch photos' })
    expect(within(sheet).getByText('Failed')).toHaveAttribute('title', '500: GPU fell over')
    expect(within(sheet).getByText('Not checked')).toBeInTheDocument()
    expect(screen.getByRole('region', { name: 'Batch progress' })).toHaveTextContent('1 of 2 done')
    await userEvent.click(within(sheet).getByRole('button', { name: '1 failed' }))
    expect(within(sheet).getAllByRole('listitem')).toHaveLength(1)
  })
})
