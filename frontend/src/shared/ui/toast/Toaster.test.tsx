import { act, fireEvent, render, screen, waitFor } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { describe, expect, it, vi } from 'vitest'
import { Toaster } from './Toaster'
import { createToasts, defaultDuration } from './toasts'

// jsdom runs no CSS animations: finish the slide-out by hand so the toast is removed
const finishLeaving = () =>
  document.querySelectorAll('.Toastify__toast').forEach((el) => fireEvent.animationEnd(el))

describe('toasts', () => {
  it('gives errors no timer and an action more time', () => {
    expect(defaultDuration('done', false)).toBe(5000)
    expect(defaultDuration('done', true)).toBe(8000)
    expect(defaultDuration('error', true)).toBeNull()
  })
})

describe('Toaster', () => {
  it('stacks toasts instead of replacing them', async () => {
    const toasts = createToasts()
    render(<Toaster toasts={toasts} />)
    act(() => void toasts.show({ title: 'Kept as is' }))
    act(() => void toasts.show({ title: 'Dumped' }))
    act(() => void toasts.show({ title: 'Kept with fixed labels' }))
    await screen.findByText('Kept with fixed labels')
    expect(screen.getByText('Kept as is')).toBeInTheDocument()
    expect(screen.getByText('Dumped')).toBeInTheDocument()
  })

  it('announces errors at once and keeps them until closed', async () => {
    const toasts = createToasts()
    render(<Toaster toasts={toasts} />)
    act(() => void toasts.show({ title: 'It broke', body: 'server said no', tone: 'error' }))
    expect(await screen.findByRole('alert')).toHaveTextContent('It brokeserver said no')
    expect(screen.queryByRole('progressbar')).not.toBeInTheDocument()
    await userEvent.click(screen.getByRole('button', { name: 'Close: It broke' }))
    finishLeaving()
    await waitFor(() => expect(screen.queryByRole('alert')).not.toBeInTheDocument())
  })

  it('runs the action and closes', async () => {
    const toasts = createToasts()
    const undo = vi.fn()
    render(<Toaster toasts={toasts} />)
    act(() => void toasts.show({ title: 'Dumped', action: { label: 'Undo', run: undo } }))
    await userEvent.click(await screen.findByRole('button', { name: 'Undo' }))
    expect(undo).toHaveBeenCalledOnce()
    finishLeaving()
    await waitFor(() => expect(screen.queryByText('Dumped')).not.toBeInTheDocument())
  })

  it('draws only its own toasts', async () => {
    const a = createToasts()
    const b = createToasts()
    render(<Toaster toasts={a} />)
    act(() => void b.show({ title: 'not mine' }))
    act(() => void a.show({ title: 'mine' }))
    await screen.findByText('mine')
    expect(screen.queryByText('not mine')).not.toBeInTheDocument()
  })
})
