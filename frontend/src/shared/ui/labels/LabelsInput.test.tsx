import { render, screen } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { describe, expect, it, vi } from 'vitest'
import { createToasts } from '../toast/toasts'
import { Toaster } from '../toast/Toaster'
import { LabelsInput } from './LabelsInput'
import { useLabels } from './useLabels'

const toasts = createToasts()
const photo = new File(['x'], 'a.jpg', { type: 'image/jpeg' })
function Boxes({ lead, onIndex = () => {} }: { lead?: string; onIndex?: (k: number | null) => void }) {
  const state = useLabels('boxes', ['a.jpg'], toasts)
  return (
    <>
      <LabelsInput state={state} photos={[photo]} lead={lead && <span>{lead}</span>} link={{ index: null, onIndex }} />
      <Toaster toasts={toasts} />
    </>
  )
}
const open = (user: ReturnType<typeof userEvent.setup>) => user.click(screen.getByRole('button', { name: 'Labels' }))
const box = () => screen.getByRole<HTMLTextAreaElement>('textbox', { name: 'Labels' })
const json = (text: string) => new File([text], 'labels.json', { type: 'application/json' })

describe('LabelsInput', () => {
  it('puts the lead, "+ Labels" and its ⓘ on one row', () => {
    render(<Boxes lead="Taken at" />)
    const row = screen.getByText('Taken at').parentElement!
    expect(row).toHaveClass('file-row')
    expect(row).toContainElement(screen.getByRole('button', { name: 'Labels' }))
    expect(row).toContainElement(screen.getByRole('img', { name: 'About labels' }))
    expect(screen.queryByRole('textbox')).toBeNull() // no box until asked for
  })

  it('opens a focused text box; Done or Escape folds it and keeps the labels', async () => {
    const user = userEvent.setup()
    render(<Boxes />)
    await open(user)
    expect(box()).toHaveFocus()
    await user.paste('[[1, 2, 3, 4]]')
    expect(screen.getByText('1 label for this photo')).toBeInTheDocument()
    await user.keyboard('{Escape}')
    expect(screen.queryByRole('textbox')).toBeNull()
    const button = screen.getByRole('button', { name: 'Labels 1' })
    expect(button).toHaveFocus()
    await user.click(button)
    expect(box()).toHaveValue('[[1, 2, 3, 4]]')
    await user.click(screen.getByRole('button', { name: 'Done' }))
    expect(screen.queryByRole('textbox')).toBeNull()
  })

  it('imports a file into the box, over what was there, and can undo that', async () => {
    const user = userEvent.setup()
    render(<Boxes />)
    const input = screen.getByLabelText<HTMLInputElement>('Labels file for this photo')
    const pick = vi.spyOn(input, 'click')
    await open(user)
    await user.click(screen.getByRole('button', { name: 'Import a file' }))
    expect(pick).toHaveBeenCalled()
    await user.upload(input, json('[[1, 2, 3, 4]]'))
    expect(await screen.findByDisplayValue(/1, 2, 3, 4/)).toBe(box())
    await user.upload(input, json('[{"name": "a.jpg", "labels": [{"category": "car", "box2d": {"x1": 5, "y1": 6, "x2": 7, "y2": 8}}]}]'))
    expect(await screen.findByDisplayValue(/"car"/)).toBe(box())
    expect(box().value).not.toContain('1, 2, 3, 4')
    await user.click(await screen.findByRole('button', { name: 'Undo' }))
    expect(box().value).toContain('1, 2, 3, 4')
  })

  it('shows what is wrong and where; Clear empties the box', async () => {
    const user = userEvent.setup()
    const { container } = render(<Boxes />)
    await open(user)
    await user.paste('[\n[1, 2, 3, 4]\n[5, 6, 7, 8]]')
    expect(screen.getByRole('alert')).toHaveTextContent('Line 2: a comma is missing at the end')
    expect(container.querySelector('.bad')).toHaveTextContent('[1, 2, 3, 4]')
    await user.click(screen.getByRole('button', { name: 'Clear' }))
    expect(box()).toHaveValue('')
    expect(screen.queryByRole('alert')).toBeNull()
  })

  it('links the line the caret is on to its box', async () => {
    const user = userEvent.setup()
    const onIndex = vi.fn()
    render(<Boxes onIndex={onIndex} />)
    await open(user)
    await user.paste('[\n[1, 2, 3, 4],\n[5, 6, 7, 8]\n]')
    box().setSelectionRange(20, 20)
    await user.keyboard('{ArrowRight}')
    expect(onIndex).toHaveBeenLastCalledWith(1)
  })
})
