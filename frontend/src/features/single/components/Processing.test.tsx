import { render, screen } from '@testing-library/react'
import { describe, expect, it } from 'vitest'
import { pendingJob, type Job, type JobStep, type JobStepId } from '../../../shared/api/client'
import { StepGrid } from './Processing'

const step = (id: JobStepId, label: string, state: JobStep['state']): JobStep => ({ id, label, state, seconds: null })

function job(steps: JobStep[], fields: Partial<Job> = {}): Job {
  return { ...pendingJob('preview'), id: 'j1', status: 'running', steps, ...fields }
}

describe('StepGrid', () => {
  it('shows the steps the server sends, with its labels', () => {
    render(<StepGrid job={job([step('depth', 'Depth from server', 'running'), step('physics', 'Weather on top', 'waiting')])} />)
    expect(screen.getByRole('region', { name: 'Depth from server, running' })).toBeInTheDocument()
    expect(screen.getByRole('region', { name: 'Weather on top, waiting' })).toBeInTheDocument()
    // a step the server does not send has no card
    expect(screen.queryByRole('region', { name: /Scene/ })).not.toBeInTheDocument()
  })

  it('shows what the photo looks like and a skipped check', () => {
    const steps = [step('source', 'Photo look', 'done'), step('check', 'Label check', 'skipped')]
    const art = { source: { timeofday: 'night', weather: 'rainy', method: 'clip' } }
    render(<StepGrid job={job(steps, { artifacts: art })} source="blob:photo" />)
    expect(screen.getByRole('region', { name: 'Your photo' })).toHaveTextContent('looks like night, rainy (CLIP)')
    expect(screen.getByRole('region', { name: 'Label check, skipped' })).toHaveTextContent('not requested')
  })
})
