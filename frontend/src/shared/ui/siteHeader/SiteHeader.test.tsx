import { fireEvent, render, screen } from '@testing-library/react'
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
})
