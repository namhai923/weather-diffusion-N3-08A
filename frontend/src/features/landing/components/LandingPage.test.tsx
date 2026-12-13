import { fireEvent, render, screen, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { describe, expect, it, vi } from 'vitest'
import { LandingPage } from './LandingPage'

const paths = { app: '/app', batch: '/app/batch', review: '/app/review' }

describe('Landing page', () => {
  it('opens the app pages in the page, and keeps them real links', async () => {
    const onGo = vi.fn()
    render(<LandingPage paths={paths} onGo={onGo} />)
    const open = screen.getByRole('link', { name: 'Try it on your photo' })
    expect(open).toHaveAttribute('href', '/app')
    await userEvent.click(open)
    expect(onGo).toHaveBeenLastCalledWith('/app')
    // a Ctrl click is left to the browser (a new tab)
    onGo.mockClear()
    fireEvent.click(open, { ctrlKey: true })
    expect(onGo).not.toHaveBeenCalled()
  })

  it('hands a chosen photo over with the app address, and ignores other files', async () => {
    const onGo = vi.fn()
    render(<LandingPage paths={paths} onGo={onGo} />)
    const drop = screen.getByLabelText(/Drop a photo to try it/)
    await userEvent.upload(drop, new File(['{}'], 'labels.json', { type: 'application/json' }), { applyAccept: false })
    expect(onGo).not.toHaveBeenCalled()
    const photo = new File(['x'], 'street.jpg', { type: 'image/jpeg' })
    await userEvent.upload(drop, photo)
    expect(onGo).toHaveBeenCalledWith('/app', photo)
  })

  it('compares clear and the chosen weather with a keyboard slider', async () => {
    render(<LandingPage paths={paths} onGo={vi.fn()} />)
    const wipe = screen.getByRole('slider', { name: /heavy rain/ })
    expect(wipe).toHaveAttribute('aria-valuenow', '44')
    wipe.focus()
    await userEvent.keyboard('{ArrowRight}{ArrowRight}')
    expect(wipe).toHaveAttribute('aria-valuenow', '54')
    await userEvent.keyboard('{End}')
    expect(wipe).toHaveAttribute('aria-valuenow', '100')
    await userEvent.click(screen.getByRole('button', { name: 'Snow' }))
    expect(screen.getByRole('button', { name: 'Snow' })).toHaveAttribute('aria-pressed', 'true')
    expect(screen.getByRole('slider', { name: /snowfall/ })).toBeInTheDocument()
  })

  it('tells the story and the steps', () => {
    render(<LandingPage paths={paths} onGo={vi.fn()} />)
    expect(screen.getByText('You make the last call. Always.')).toBeInTheDocument()
    const steps = screen.getByRole('region', { name: /clear-day photos/ })
    expect(within(steps).getAllByRole('listitem').map((li) => li.textContent)).toEqual([
      'The WeatherGen way',
      'Pick a weather',
      'Check the labels',
      'Keep the good ones',
    ])
  })

  it('lists the sections and glides to the one clicked', async () => {
    render(<LandingPage paths={paths} onGo={vi.fn()} />)
    const nav = screen.getByRole('navigation', { name: 'Page sections' })
    const links = within(nav).getAllByRole('link')
    expect(links.map((a) => a.textContent)).toEqual([
      'Features',
      'Weathers',
      'Why WeatherGen',
      'The workflow',
      '45-second video',
    ])
    // every link points at a section of the page
    for (const a of links) expect(document.querySelector(a.getAttribute('href')!)).not.toBeNull()
    const scroll = vi.fn()
    Element.prototype.scrollIntoView = scroll
    await userEvent.click(within(nav).getByRole('link', { name: 'Why WeatherGen' }))
    expect(scroll).toHaveBeenCalledWith({ behavior: 'auto', block: 'start' })
    expect(within(nav).getByRole('link', { name: 'Why WeatherGen' })).toHaveAttribute('aria-current', 'location')
  })
})
