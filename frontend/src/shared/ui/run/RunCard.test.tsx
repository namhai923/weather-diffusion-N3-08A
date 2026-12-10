import { render, screen } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { describe, expect, it, vi } from 'vitest'
import { RunCard } from './RunCard'

const estimate = { seconds: 3, note: 'from your last run', measured: true }

describe('RunCard', () => {
  it('puts the time estimate in the button without changing its name', () => {
    render(
      <RunCard label="Run" useDiffusion={false} onUseDiffusion={() => {}} estimate={estimate} seed={42} onSeed={() => {}}>
        {(eta, etaId) => (
          <button type="button" aria-describedby={etaId}>
            Generate {eta}
          </button>
        )}
      </RunCard>,
    )
    const button = screen.getByRole('button', { name: 'Generate' })
    expect(button).toHaveTextContent('≈ 3 s')
    expect(button).toHaveAccessibleDescription(/Estimated time ≈ 3 s/)
  })

  it('explains real diffusion in its ⓘ and picks a new random seed', async () => {
    const onSeed = vi.fn()
    render(
      <RunCard label="Run" useDiffusion={false} onUseDiffusion={() => {}} estimate={estimate} seed={42} onSeed={onSeed}>
        {() => null}
      </RunCard>,
    )
    await userEvent.hover(screen.getByRole('img', { name: 'About real diffusion' }))
    expect(screen.getByRole('tooltip')).toHaveTextContent(/On AI redraws the photo.*Off Quick preview/)
    await userEvent.click(screen.getByRole('button', { name: 'New random seed' }))
    expect(onSeed).toHaveBeenCalledWith(expect.any(Number))
  })

  it('squashes its knob again on every flip of the switch', async () => {
    const { rerender } = render(
      <RunCard label="Run" useDiffusion={false} onUseDiffusion={() => {}} estimate={estimate} seed={42} onSeed={() => {}}>
        {() => null}
      </RunCard>,
    )
    const box = screen.getByRole('checkbox', { name: 'Real diffusion' })
    const sw = box.closest('label')!
    expect(sw.className).toBe('switch') // no squash when the page opens
    await userEvent.click(box)
    expect(sw).toHaveClass('squash-1')
    rerender(
      <RunCard label="Run" useDiffusion onUseDiffusion={() => {}} estimate={estimate} seed={42} onSeed={() => {}}>
        {() => null}
      </RunCard>,
    )
    await userEvent.click(box)
    expect(sw).toHaveClass('squash-0')
  })
})
