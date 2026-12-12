import { act, fireEvent, render, screen } from '@testing-library/react'
import { afterEach, describe, expect, it } from 'vitest'
import { setLanguage } from '../../i18n/i18n'
import { LanguageSwitch } from './LanguageSwitch'

describe('LanguageSwitch', () => {
  afterEach(() => act(() => setLanguage('en')))

  it('moves the thumb to the language picked, and leaves it still on a second press', () => {
    const { container } = render(<LanguageSwitch />)
    const group = container.querySelector('.lang-switch') as HTMLElement
    const thumb = container.querySelector('.lang-thumb') as HTMLElement
    expect(group.style.getPropertyValue('--at')).toBe('0')
    expect(thumb.className).toBe('lang-thumb')

    fireEvent.click(screen.getByRole('button', { name: 'Vietnamese' }))
    expect(group.style.getPropertyValue('--at')).toBe('1')
    expect(thumb.className).toBe('lang-thumb squash-1')
    expect(container.querySelectorAll('button[aria-pressed="true"]')).toHaveLength(1)

    fireEvent.click(container.querySelector('button[lang="vi"]') as HTMLElement)
    expect(thumb.className).toBe('lang-thumb squash-1')
  })
})
