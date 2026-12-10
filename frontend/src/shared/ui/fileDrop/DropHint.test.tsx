import { render } from '@testing-library/react'
import { describe, expect, it } from 'vitest'
import { DropHint } from './DropHint'

describe('DropHint', () => {
  it('shows the mascot and what may be dropped, hidden from screen readers', () => {
    const { container } = render(<DropHint>Drop photos or a labels .json</DropHint>)
    const hint = container.querySelector('.drop-hint')!
    expect(hint).toHaveAttribute('aria-hidden', 'true')
    expect(hint).toHaveTextContent('Drop photos or a labels .json')
    expect(hint.querySelector('.drop-ants rect')).not.toBeNull()
    expect(hint.querySelector('svg.mascot')).not.toBeNull()
  })
})
