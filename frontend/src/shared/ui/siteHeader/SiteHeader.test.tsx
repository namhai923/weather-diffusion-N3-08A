import { act, fireEvent, render, screen, within } from '@testing-library/react'
import { describe, expect, it, vi } from 'vitest'
import { SiteHeader } from './SiteHeader'

describe('SiteHeader', () => {
  it('handles the logo and the page links in the page, without #ids in the address', () => {
    const onBrand = vi.fn()
    const toReport = vi.fn()
    const toApp = vi.fn()
    render(<SiteHeader home="/" onBrand={onBrand} report={{ href: '/report', onGo: toReport }} app={{ href: '/app', onGo: toApp }} />)
    fireEvent.click(screen.getByRole('link', { name: 'WeatherGen home' }))
    fireEvent.click(screen.getByRole('link', { name: 'Report' }))
    fireEvent.click(screen.getByRole('link', { name: /Open the app/ }))
    expect([onBrand, toReport, toApp].map((f) => f.mock.calls.length)).toEqual([1, 1, 1])
    expect(window.location.hash).toBe('')
    expect(screen.getByRole('link', { name: /GitHub/ })).toHaveAttribute('target', '_blank')
  })

  it('marks the page shown', () => {
    render(<SiteHeader home="/" onBrand={() => {}} report={{ href: '/report', onGo: () => {} }} app={{ href: '/app', onGo: () => {} }} current="report" />)
    expect(screen.getByRole('link', { name: 'Report' })).toHaveAttribute('aria-current', 'page')
  })
  it('lists the sections of the page and glides to the one clicked', () => {
    const sections = [
      { id: 'one', label: 'landing.nav.features' },
      { id: 'two', label: 'landing.nav.why' },
    ]
    render(
      <>
        <SiteHeader home="/" onBrand={() => {}} report={{ href: '/report', onGo: () => {} }} app={{ href: '/app', onGo: () => {} }} sections={sections} />
        <section id="one" />
        <section id="two" />
      </>,
    )
    const nav = screen.getByRole('navigation', { name: 'Page sections' })
    const links = within(nav).getAllByRole('link')
    expect(links.map((a) => a.textContent)).toEqual(['Features', 'Why WeatherGen'])
    expect(links.map((a) => a.getAttribute('href'))).toEqual(['#one', '#two'])
    const scroll = vi.fn()
    Element.prototype.scrollIntoView = scroll
    fireEvent.click(links[1])
    expect(scroll).toHaveBeenCalledWith({ behavior: 'auto', block: 'start' })
    expect(links[1]).toHaveAttribute('aria-current', 'location')
    expect(window.location.hash).toBe('')
  })

  it('shows no section links on pages without sections', () => {
    render(<SiteHeader home="/" onBrand={() => {}} report={{ href: '/report', onGo: () => {} }} app={{ href: '/app', onGo: () => {} }} />)
    expect(screen.queryByRole('navigation', { name: 'Page sections' })).toBeNull()
  })
  it('keeps the clicked link marked while the page glides past the other sections', () => {
    let report: IntersectionObserverCallback = () => {}
    vi.stubGlobal(
      'IntersectionObserver',
      class {
        constructor(cb: IntersectionObserverCallback) {
          report = cb
        }
        observe() {}
        disconnect() {}
      },
    )
    vi.useFakeTimers()
    try {
      const sections = [
        { id: 'one', label: 'landing.nav.features' },
        { id: 'two', label: 'landing.nav.weathers' },
        { id: 'three', label: 'landing.nav.video' },
      ]
      render(
        <>
          <SiteHeader home="/" onBrand={() => {}} report={{ href: '/report', onGo: () => {} }} app={{ href: '/app', onGo: () => {} }} sections={sections} />
          <section id="one" />
          <section id="two" />
          <section id="three" />
        </>,
      )
      const passing = (id: string) =>
        act(() => report([{ target: document.getElementById(id)!, isIntersecting: true } as unknown as IntersectionObserverEntry], {} as IntersectionObserver))
      Element.prototype.scrollIntoView = vi.fn()
      const video = screen.getByRole('link', { name: 'Intro video' })
      fireEvent.click(video)
      // the glide passes the middle section: the mark stays on the one clicked
      fireEvent.scroll(window)
      passing('two')
      expect(video).toHaveAttribute('aria-current', 'location')
      expect(screen.getByRole('link', { name: 'Weathers' })).not.toHaveAttribute('aria-current')
      // once the page is still, scrolling marks the section on screen again
      act(() => vi.advanceTimersByTime(200))
      passing('one')
      expect(screen.getByRole('link', { name: 'Features' })).toHaveAttribute('aria-current', 'location')
    } finally {
      vi.useRealTimers()
      vi.unstubAllGlobals()
    }
  })
})
