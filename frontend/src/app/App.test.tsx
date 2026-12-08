import { render, screen, waitFor, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { afterEach, beforeAll, describe, expect, it, vi } from 'vitest'
import { answerJobs } from '../shared/api/fakeServer'
import App from './App'

// The app shell: the sidebar, the routes, and what the views share (the run timing).

// batch and review load lazily; load them once up front so no test waits for the first import
beforeAll(() => Promise.all([import('../features/batch'), import('../features/review/page')]), 20000)

afterEach(() => vi.restoreAllMocks())

describe('App shell', () => {
  it('folds the menu to icons and remembers it', async () => {
    localStorage.clear()
    const { unmount } = render(<App />)
    const nav = screen.getByRole('navigation', { name: 'Main' })
    await userEvent.click(within(nav).getByRole('button', { name: 'Fold the menu' }))
    expect(nav).toHaveClass('folded')
    expect(within(nav).getByRole('link', { name: 'Batch' })).toHaveAttribute('title', 'Batch')
    unmount()
    render(<App />)
    expect(screen.getByRole('navigation', { name: 'Main' })).toHaveClass('folded')
    await userEvent.click(screen.getByRole('button', { name: 'Show the menu' }))
    expect(screen.getByRole('navigation', { name: 'Main' })).not.toHaveClass('folded')
    localStorage.clear()
  })

  it('learns the time per image from a single run and uses it for batch too', async () => {
    URL.createObjectURL = vi.fn(() => 'blob:preview')
    URL.revokeObjectURL = vi.fn()
    answerJobs({ image: 'AAAA', meta: {} }, { elapsed_s: 7 })
    render(<App />)
    const run = screen.getByRole('region', { name: 'Run' })
    expect(run).toHaveTextContent('≈ 3 s')
    expect(run).toHaveTextContent('typical')
    await userEvent.upload(screen.getByLabelText('Photo'), new File(['x'], 'a.jpg', { type: 'image/jpeg' }))
    await userEvent.click(screen.getByRole('button', { name: 'Generate' }))
    await screen.findByAltText('generated')
    expect(run).toHaveTextContent('≈ 7 s')
    expect(run).toHaveTextContent('from your last run')
    await userEvent.click(screen.getByRole('button', { name: 'Batch' }))
    expect(await screen.findByRole('region', { name: 'Batch run' }, { timeout: 5000 })).toHaveTextContent('≈ 7 s per photo')
  })

  describe('routes', () => {
    afterEach(() => {
      window.location.hash = ''
    })

    it('opens batch from the old #batch link', async () => {
      window.location.hash = '#batch'
      render(<App />)
      expect(await screen.findByRole('region', { name: 'Batch run' }, { timeout: 5000 })).toBeInTheDocument()
      expect(screen.getByRole('link', { name: 'Batch' })).toHaveAttribute('aria-current', 'page')
    })

    it('sends an unknown address to Generate', async () => {
      window.location.hash = '#/nowhere'
      render(<App />)
      await waitFor(() => expect(window.location.hash).toBe('#/'))
      expect(screen.getByRole('link', { name: 'Generate' })).toHaveAttribute('aria-current', 'page')
    })

    it('switches views from the sidebar and the top bar', async () => {
      render(<App />)
      await userEvent.click(screen.getByRole('link', { name: /Review queue/ }))
      expect(window.location.hash).toBe('#/review')
      await userEvent.click(screen.getByRole('link', { name: 'Generate' }))
      expect(window.location.hash).toBe('#/')
      await userEvent.click(screen.getByRole('button', { name: 'Batch' }))
      expect(window.location.hash).toBe('#/batch')
    })
  })
})
