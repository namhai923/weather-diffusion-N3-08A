import { fireEvent, render, screen, within } from '@testing-library/react'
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
})
