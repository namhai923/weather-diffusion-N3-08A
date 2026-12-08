import { fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { afterEach, describe, expect, it, vi } from 'vitest'
import type { Verification } from '../../../shared/api/client'
import { DEFAULT_WEATHER } from '../../../shared/lib/presets'
import { answerJobs, verification } from '../../../shared/api/fakeServer'
import { makeItem, type ReviewItem } from '../model/review'
import { createReviewQueue, memoryStore, type ReviewStore } from '../model/reviewQueue'
import { ReviewView } from './ReviewView'

afterEach(() => vi.restoreAllMocks())

const check = (decision: Verification['decision'], kept: boolean): Verification =>
  verification({
    decision,
    reasons: kept ? [] : ['1 of 2 labeled objects kept (0.50 < 0.70); 1 lost'],
    kept: kept ? 2 : 1,
    kept_rate: kept ? 1 : 0.5,
    invented: 1,
    objects: [
      { index: 0, category: 'car', box: [10, 10, 60, 50], size: 'medium', kept: true, iou: 0.8 },
      { index: 1, category: 'car', box: [100, 10, 160, 60], size: 'medium', kept, iou: kept ? 0.7 : null },
    ],
    invented_objects: [{ box: [200, 20, 240, 60], label: 'person', score: 0.8 }],
  })

function seed(name: string, decision: Verification['decision'], addedAt: string, kept = true): ReviewItem {
  return {
    ...makeItem({
      sourceName: `${name}.jpg`,
      source: new Blob(['x'], { type: 'image/jpeg' }),
      weather: { ...DEFAULT_WEATHER, precipitation: 85 },
      weatherId: 'rain',
      weatherName: 'Rainy',
      useDiffusion: false,
      labels: [
        { box: [10, 10, 60, 50], category: 'car' },
        { box: [100, 10, 160, 60], category: 'car' },
      ],
      result: { image: 'AAAA', meta: {}, verification: check(decision, kept) },
    }),
    addedAt,
  }
}

async function renderReview(items: ReviewItem[]) {
  const store: ReviewStore = memoryStore()
  for (const i of items) await store.put(i)
  render(<ReviewView reviewQueue={createReviewQueue(store)} active />)
  await screen.findByRole('region', { name: 'Image under review' })
  // jsdom loads no images: give the generated one its pixel size so the boxes draw
  const img = screen.getByAltText('generated')
  Object.defineProperty(img, 'naturalWidth', { value: 320 })
  Object.defineProperty(img, 'naturalHeight', { value: 180 })
  fireEvent.load(img)
  return store
}

const card = () => screen.getByRole('region', { name: 'Image under review' })

describe('Review queue', () => {
  it('shows rejects first and leaves passed images out', async () => {
    await renderReview([seed('aaa', 'review', '1'), seed('bbb', 'reject', '2', false), seed('ccc', 'pass', '3')])
    expect(within(card()).getByRole('heading')).toHaveTextContent('bbb · Rainy')
    expect(card()).toHaveTextContent('1 of 2 labeled objects kept')
    const list = screen.getByRole('region', { name: 'To review' })
    expect(within(list).getAllByRole('listitem')).toHaveLength(2)
    await userEvent.click(within(list).getByRole('button', { name: '+ Passed' }))
    expect(within(list).getAllByRole('listitem')).toHaveLength(3)
  })

  it('keeps an image as is and moves on to the next one', async () => {
    const store = await renderReview([seed('aaa', 'review', '1'), seed('bbb', 'reject', '2', false)])
    await userEvent.click(screen.getByRole('button', { name: /Keep as is/ }))
    expect(within(card()).getByRole('heading')).toHaveTextContent('aaa · Rainy')
    expect(screen.getByRole('region', { name: 'Review progress' })).toHaveTextContent('1 of 2 reviewed')
    await waitFor(async () => expect((await store.all()).find((i) => i.sourceName === 'bbb.jpg')?.decision).toBe('keep'))
    // the check said reject, the reviewer kept it as is: a disagreement
    expect(screen.getByRole('region', { name: 'Review progress' })).toHaveTextContent('agreed with you on 0 of 1')
  })

  it('takes the keys: D dumps, arrows move', async () => {
    await renderReview([seed('aaa', 'review', '1'), seed('bbb', 'review', '2')])
    await userEvent.keyboard('{ArrowRight}')
    expect(within(card()).getByRole('heading')).toHaveTextContent('bbb')
    await userEvent.keyboard('d')
    expect(screen.getByRole('region', { name: 'Review progress' })).toHaveTextContent(/1\s*dumped/)
  })

  it('only keeps edited labels as "fixed"', async () => {
    const store = await renderReview([seed('aaa', 'review', '1', false)])
    const keepAsIs = screen.getByRole('button', { name: /Keep as is/ })
    const keepFixed = screen.getByRole('button', { name: /Keep with fixed labels/ })
    expect(keepFixed).toBeDisabled()

    // delete the lost car, then add the new person the detector found
    await userEvent.click(screen.getByRole('button', { name: 'car, lost' }))
    await userEvent.click(screen.getByRole('button', { name: 'Delete box' }))
    await userEvent.click(screen.getByRole('button', { name: 'Add the new person as a label' }))
    expect(screen.getByRole('combobox', { name: 'Category' })).toHaveValue('pedestrian')
    expect(screen.getByText(/Labels changed/)).toBeInTheDocument()
    expect(keepAsIs).toBeDisabled()

    await userEvent.click(keepFixed)
    await waitFor(async () => {
      const [saved] = await store.all()
      expect(saved.decision).toBe('fixed')
      expect(saved.edited).toEqual([
        { box: [10, 10, 60, 50], category: 'car' },
        { box: [200, 20, 240, 60], category: 'pedestrian' },
      ])
    })
  })

  it('undoes a label change and resets to the original labels', async () => {
    await renderReview([seed('aaa', 'review', '1', false)])
    await userEvent.click(screen.getByRole('button', { name: 'car, kept' }))
    await userEvent.selectOptions(screen.getByRole('combobox', { name: 'Category' }), 'truck')
    expect(screen.getByRole('button', { name: 'truck, edited' })).toBeInTheDocument()
    await userEvent.click(screen.getByRole('button', { name: 'Undo' }))
    expect(screen.getByRole('button', { name: 'car, kept' })).toBeInTheDocument()
    expect(screen.queryByText(/Labels changed/)).not.toBeInTheDocument()
  })

  it('regenerates with the next seed and the original labels', async () => {
    const result = { image: 'BBBB', meta: {}, verification: check('pass', true) }
    const fetchMock = answerJobs(result)
    const store = await renderReview([seed('aaa', 'reject', '1', false)])
    await userEvent.click(screen.getByRole('button', { name: /Regenerate/ }))
    await waitFor(async () => expect((await store.all())[0].weather.seed).toBe(43))
    const body = fetchMock.mock.calls[0][1]?.body as FormData
    expect(body.get('seed')).toBe('43')
    expect(JSON.parse(body.get('boxes') as string)).toHaveLength(2)
    expect(screen.getByAltText('generated')).toHaveAttribute('src', 'data:image/jpeg;base64,BBBB')
  })
})
