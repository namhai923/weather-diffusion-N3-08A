import { fireEvent, render, screen, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { describe, expect, it } from 'vitest'
import type { Box } from '../../api/client'
import { verification } from '../../api/fakeServer'
import { CheckedImage, LabelCheck } from './LabelCheck'

const box: Box = [0, 0, 10, 10]
const object = (index: number, category: string, size: 'small' | 'large', kept: boolean) => ({
  index,
  category,
  box,
  size,
  kept,
  iou: kept ? 0.8 : null,
})

describe('CheckedImage', () => {
  it('draws the same objects on the original, without what is new on the result', () => {
    const v = verification({
      objects: [object(0, 'car', 'small', true), object(1, 'car', 'small', false)],
      invented_objects: [{ box, label: 'car', score: 0.9 }],
    })
    const { container } = render(<CheckedImage src="x" alt="original" before verification={v} />)
    fireEvent.load(screen.getByAltText('original'))
    expect([...container.querySelectorAll('rect')].map((r) => r.getAttribute('class'))).toEqual(['kept', 'lost'])
  })
})

describe('LabelCheck', () => {
  it('says what happened in one line and keeps the reasons behind the ⓘ', async () => {
    const v = verification({
      decision: 'review',
      reasons: ['2 small cars lost'],
      baseline: 7,
      kept: 4,
      invented: 1,
      objects: [
        object(0, 'car', 'small', false),
        object(1, 'car', 'small', false),
        object(2, 'person', 'large', false),
        object(3, 'car', 'large', true),
      ],
    })
    render(<LabelCheck verification={v} />)
    const card = screen.getByRole('region', { name: 'Label check' })
    expect(card).toHaveTextContent('Needs review')
    expect(card).toHaveTextContent('4 of 7 matched · 2 small cars, 1 large person lost · 1 new without a label')
    expect(card).toHaveTextContent('4/7')
    expect(screen.queryByRole('tooltip')).toBeNull()
    await userEvent.hover(screen.getByRole('button', { name: 'About this check' }))
    const tip = within(card).getByRole('tooltip')
    // a short note: what was compared, the weather and layout scores (no repeat of the line above)
    expect(tip).toHaveTextContent(/Compared with\s*your labels/)
    expect(tip).toHaveTextContent(/Weather\s*looks like a rainy street/)
    expect(tip).toHaveTextContent(/Layout\s*80% like the original/)
    expect(tip).not.toHaveTextContent('lost')
  })

  it('counts every label, also the ones that could not be compared', async () => {
    render(<LabelCheck verification={verification({ decision: 'review', gt_boxes: 6, checkable: 5, baseline: 1, kept: 1 })} />)
    const card = screen.getByRole('region', { name: 'Label check' })
    expect(card).toHaveTextContent('1/6')
    expect(card).toHaveTextContent('1 of 6 matched')
    await userEvent.hover(screen.getByRole('button', { name: 'About this check' }))
    expect(screen.getByRole('tooltip')).toHaveTextContent("Not compared 4 not found in your photo, 1 can't be checked")
    expect(card).not.toHaveTextContent('All labels still fit')
  })

  it('names a pass and a reject as on the board', () => {
    const { rerender } = render(<LabelCheck verification={verification()} />)
    expect(screen.getByText('Pass')).toBeInTheDocument()
    expect(screen.getByText('All labels still fit')).toBeInTheDocument()
    rerender(<LabelCheck verification={verification({ decision: 'reject', kept: 0 })} />)
    expect(screen.getByText('Rejected')).toBeInTheDocument()
  })

  it('holds its place, dimmed, while a run goes', () => {
    render(<LabelCheck title="Label check" waiting actions={<button type="button">Try another seed</button>} />)
    const card = screen.getByRole('region', { name: 'Label check' })
    expect(card).toHaveClass('waiting')
    expect(card).toHaveTextContent('–')
    expect(screen.getByRole('button', { name: 'Try another seed' })).toBeInTheDocument()
  })
})
