import { render, screen } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { describe, expect, it } from 'vitest'
import type { JobStep } from '../../api/client'
import { job } from '../../api/fakeServer'
import { RunProgress } from './RunProgress'

describe('RunProgress', () => {
  it('turns the weather spinner while the run starts and says why behind the ⓘ', async () => {
    const { container } = render(<RunProgress job={job({ status: 'queued', queue_position: null, steps: [] })} />)
    expect(screen.getByRole('heading', { name: /Starting/ })).toBeInTheDocument()
    expect(container.querySelector('.run-spinner .spinner')).not.toBeNull()
    // read out to screen readers, shown to the eye on the ⓘ
    expect(screen.getByRole('status')).toHaveTextContent('The server is waking up')
    await userEvent.hover(screen.getByRole('button', { name: 'Why it waits' }))
    expect(screen.getByRole('tooltip')).toHaveTextContent('The first run takes longer.')
  })

  it('says its place in line while it waits', () => {
    render(<RunProgress job={job({ status: 'queued', queue_position: 2, steps: [] })} />)
    expect(screen.getByRole('heading', { name: /Waiting in line · number 2/ })).toBeInTheDocument()
    expect(screen.getByRole('status')).toHaveTextContent('2 pictures ahead of yours.')
  })

  it('drops the spinner once the steps run', () => {
    const steps: JobStep[] = [
      { id: 'depth', label: 'Depth map', state: 'done', seconds: 0.5 },
      { id: 'scene', label: 'Scene', state: 'running', seconds: null },
    ]
    const { container } = render(<RunProgress job={job({ status: 'running', steps })} />)
    expect(screen.getByRole('heading', { name: 'Step 2 of 2 · scene' })).toBeInTheDocument()
    expect(container.querySelector('.run-spinner')).toBeNull()
    expect(screen.queryByRole('status')).toBeNull()
    expect(screen.getByRole('progressbar')).toHaveAttribute('aria-valuenow', '50')
  })
})
