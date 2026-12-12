import { render, screen, waitFor, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { afterEach, beforeAll, describe, expect, it, vi } from 'vitest'
import { answerJobs } from '../shared/api/fakeServer'
import App from './App'
import { renderApp } from './renderApp'

// The app shell: the sidebar, the routes, and what the views share (the run timing).

// batch and review load lazily; load them once up front so no test waits for the first import
beforeAll(() => Promise.all([import('../features/batch'), import('../features/review/page')]), 20000)

afterEach(() => vi.restoreAllMocks())

describe('App shell', () => {
  it('folds the menu to icons and remembers it', async () => {
    localStorage.clear()
    const { unmount } = await renderApp()
    const nav = screen.getByRole('navigation', { name: 'Main' })
    await userEvent.click(within(nav).getByRole('button', { name: 'Fold the menu' }))
    expect(nav).toHaveClass('folded')
    expect(within(nav).getByRole('link', { name: 'Batch' })).toHaveAttribute('title', 'Batch')
    unmount()
    await renderApp()
    expect(screen.getByRole('navigation', { name: 'Main' })).toHaveClass('folded')
    await userEvent.click(screen.getByRole('button', { name: 'Show the menu' }))
    expect(screen.getByRole('navigation', { name: 'Main' })).not.toHaveClass('folded')
    localStorage.clear()
  })

  it('learns the time per image from a single run and uses it for batch too', async () => {
    URL.createObjectURL = vi.fn(() => 'blob:preview')
    URL.revokeObjectURL = vi.fn()
    answerJobs({ image: 'AAAA', meta: {} }, { elapsed_s: 7 })
    await renderApp()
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
      window.history.replaceState(null, '', '/app')
    })

    it('opens batch from the old #batch link', async () => {
      await renderApp('/#batch')
      expect(await screen.findByRole('region', { name: 'Batch run' }, { timeout: 5000 })).toBeInTheDocument()
      expect(screen.getByRole('link', { name: 'Batch' })).toHaveAttribute('aria-current', 'page')
    })

    it('moves old hash links into /app', async () => {
      await renderApp('/#/review')
      await waitFor(() => expect(window.location.pathname).toBe('/app/review'))
      expect(screen.getByRole('link', { name: /Review queue/ })).toHaveAttribute('aria-current', 'page')
    })

    it('shows the landing page at / and opens the app from it', async () => {
      window.history.replaceState(null, '', '/')
      render(<App />)
      await userEvent.click(await screen.findByRole('link', { name: 'Open the app' }, { timeout: 5000 }))
      await screen.findByRole('navigation', { name: 'Main' }, { timeout: 5000 })
      expect(window.location.pathname).toBe('/app')
      expect(screen.queryByRole('link', { name: 'Open the app' })).not.toBeInTheDocument()
    })

    it('hands a photo chosen on the landing page to Generate', async () => {
      URL.createObjectURL = vi.fn(() => 'blob:preview')
      URL.revokeObjectURL = vi.fn()
      window.history.replaceState(null, '', '/')
      render(<App />)
      const drop = await screen.findByLabelText(/Drop a photo to try it/, {}, { timeout: 5000 })
      await userEvent.upload(drop, new File(['x'], 'street.jpg', { type: 'image/jpeg' }))
      await screen.findByRole('navigation', { name: 'Main' }, { timeout: 5000 })
      expect(window.location.pathname).toBe('/app')
      expect(screen.getByRole('button', { name: 'Generate' })).toBeEnabled()
    })

    it('opens the technical report from the landing page and the app from the report', async () => {
      window.history.replaceState(null, '', '/')
      render(<App />)
      await userEvent.click(await screen.findByRole('link', { name: 'Report' }, { timeout: 5000 }))
      expect(await screen.findByRole('heading', { level: 1, name: /Changing the weather/ }, { timeout: 5000 })).toBeInTheDocument()
      expect(window.location.pathname).toBe('/report')
      await userEvent.click(screen.getByRole('link', { name: /Open the app/ }))
      await screen.findByRole('navigation', { name: 'Main' }, { timeout: 5000 })
      expect(window.location.pathname).toBe('/app')
    })

    it('sends an unknown address outside the app to the landing page', async () => {
      window.history.replaceState(null, '', '/nowhere')
      render(<App />)
      expect(await screen.findByRole('heading', { level: 1, name: /Clear day to/ }, { timeout: 5000 })).toBeInTheDocument()
      expect(window.location.pathname).toBe('/')
    })

    it('sends an unknown address to Generate', async () => {
      await renderApp('/app/nowhere')
      await waitFor(() => expect(window.location.pathname).toBe('/app'))
      expect(screen.getByRole('link', { name: 'Generate' })).toHaveAttribute('aria-current', 'page')
    })

    it('switches views from the sidebar and the top bar', async () => {
      await renderApp()
      await userEvent.click(screen.getByRole('link', { name: /Review queue/ }))
      expect(window.location.pathname).toBe('/app/review')
      await userEvent.click(screen.getByRole('link', { name: 'Generate' }))
      expect(window.location.pathname).toBe('/app')
      await userEvent.click(screen.getByRole('button', { name: 'Batch' }))
      expect(window.location.pathname).toBe('/app/batch')
    })
  })
})
