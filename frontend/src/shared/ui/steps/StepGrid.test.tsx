import { render, screen } from '@testing-library/react'
import { describe, expect, it } from 'vitest'
import { pendingJob, type Job, type JobStep, type JobStepId } from '../../api/client'
import { HowItWasMade, StepGrid } from './StepGrid'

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
    expect(screen.getByRole('list', { name: 'About the photo' })).toHaveTextContent('night · rainyno labels')
    expect(screen.getByRole('region', { name: 'Label check, skipped' })).toHaveTextContent('Not requested')
  })

  it('closes a finished run with its details and the record as a .json download', () => {
    const meta = {
      seed: 42,
      strength: 0.551,
      base_model: 'SG161222/Realistic_Vision_V5.1_noVAE',
      device: 'cuda',
      used_diffusion: true,
      work_resolution: '1024x576',
      box_pin: true,
      box_pin_cells: 12,
      box_pin_small: 0.9,
      box_pin_large: 0.7,
      depth_source: 'depth-anything/Depth-Anything-V2-Base-hf',
      scene: 'street',
    }
    const done = job([step('depth', 'Depth', 'done')], { status: 'done', diffusion: { step: 17, steps: 30 } })
    const record = { meta, name: 'b1c66a42-6f7d68ca_rain_s42' }
    const { rerender } = render(<StepGrid job={{ ...done, status: 'running' }} record={record} />)
    // not while the run goes on
    expect(screen.queryByRole('region', { name: 'Run details' })).not.toBeInTheDocument()

    rerender(<StepGrid job={done} record={record} />)
    const card = screen.getByRole('region', { name: 'Run details' })
    expect(card).toHaveTextContent('Realistic Vision 5.1 on GPU')
    expect(card).toHaveTextContent('42 (same seed, same image)')
    expect(card).toHaveTextContent('boxes held still during diffusion, small ones longer')
    // what the step cards show is not repeated
    expect(card).not.toHaveTextContent('1024')
    expect(card).not.toHaveTextContent('strength')
    const link = screen.getByRole('link', { name: 'Download run record (.json)' })
    expect(link).toHaveAttribute('download', 'b1c66a42-6f7d68ca_rain_s42.json')
    expect(decodeURIComponent(link.getAttribute('href')!.split(',')[1])).toContain('"seed": 42')
  })

  it('marks only the steps and pictures that come in while the grid shows the job', () => {
    const before = job([step('depth', 'Depth', 'running'), step('scene', 'Scene', 'done')], { artifacts: { segmentation: 'c2Vn' } })
    const { container, rerender } = render(<StepGrid job={before} />)
    expect(container.querySelector('.just-done')).toBeNull()
    expect(container.querySelector('[class*="arrive-"]')).toBeNull()

    const after = job([step('depth', 'Depth', 'done'), step('scene', 'Scene', 'done')], { artifacts: { segmentation: 'c2Vn', depth: 'ZGVw' } })
    rerender(<StepGrid job={after} />)
    // depth finished and its map came in now; scene was already done
    const depthCard = screen.getByRole('region', { name: 'Depth, done' })
    expect(depthCard.querySelector('.step-dot.just-done')).not.toBeNull()
    expect(depthCard.querySelector('img.arrive-scan')).not.toBeNull()
    expect(screen.getByRole('region', { name: 'Scene, done' }).querySelector('.just-done, [class*="arrive-"]')).toBeNull()

    // a new job (the next image of a batch) starts over
    rerender(<StepGrid job={{ ...after, id: 'j2' }} />)
    expect(container.querySelector('.just-done')).toBeNull()
  })

  it('pops the prompt in when it comes', () => {
    const steps = [step('prompt', 'Prompt', 'running'), step('physics', 'Weather on top', 'done'), step('check', 'Label check', 'running')]
    const { rerender } = render(<StepGrid job={job(steps, { artifacts: { physics: 'cGh5' } })} />)
    expect(screen.getByRole('region', { name: 'Label check, running' })).toHaveTextContent('Looking for every label again…')

    const prompt = { text: 'heavy rain, wet road', negative: '', dropped: ['8k'], strength: 0.5, scales: null }
    rerender(<StepGrid job={job(steps, { artifacts: { physics: 'cGh5', prompt } })} />)
    expect(screen.getByRole('list', { name: 'Prompt phrases' })).toHaveClass('arrive')
  })

  it('shows one pip per step on the summary', () => {
    const steps = [step('depth', 'Depth', 'done'), step('scene', 'Scene', 'running'), step('diffusion', 'Diffusion', 'skipped'), step('check', 'Label check', 'waiting')]
    const { container } = render(<HowItWasMade job={job(steps)} />)
    expect([...container.querySelectorAll('.step-pips i')].map((i) => i.className)).toEqual(['done', 'running', 'waiting'])
  })

  it('says why no box was pinned in a preview', () => {
    const meta = { used_diffusion: false, device: 'cpu', box_pin: false, box_pin_skipped: 'no diffusion', depth_source: 'ramp' }
    render(<StepGrid job={job([], { status: 'done' })} record={{ meta, name: 'x' }} />)
    const card = screen.getByRole('region', { name: 'Run details' })
    expect(card).toHaveTextContent('physics preview, no diffusion on CPU')
    expect(card).toHaveTextContent('not held: no diffusion')
    expect(card).toHaveTextContent('top-to-bottom ramp (no depth model)')
  })
})

describe('StepGrid content', () => {
  it('shows the weather layer and the restored details as two pictures', () => {
    const steps = [step('physics', 'Weather on top', 'done'), step('details', 'Details restored', 'done')]
    render(<StepGrid job={job(steps, { artifacts: { physics: 'cGh5', details: 'ZGV0' } })} />)
    const card = screen.getByRole('region', { name: 'Details restored, done' })
    expect(card).toHaveTextContent('Edges and signs brought back from your photo')
    expect(screen.getByAltText('The final picture, its details restored')).toHaveAttribute('src', 'data:image/jpeg;base64,ZGV0')
    expect(screen.getByAltText('The picture with the weather on')).toHaveAttribute('src', 'data:image/jpeg;base64,cGh5')
  })

  it('shows the restored details up close, zooming in only while you watch', () => {
    const steps = [step('details', 'Details restored', 'running')]
    const done = job([step('details', 'Details restored', 'done')], {
      artifacts: { physics: 'cGh5', details: 'ZGV0', details_zoom: { before: 'YmVm', after: 'YWZ0', at: [0.25, 0.5, 0.2] } },
    })
    const { container, rerender, unmount } = render(<StepGrid job={job(steps)} />)
    rerender(<StepGrid job={done} />)
    const alt = 'A close-up of the final picture, its details restored'
    expect(screen.getByAltText(alt)).toHaveAttribute('src', 'data:image/jpeg;base64,YWZ0')
    expect(container.querySelector('.closeup-in')).not.toBeNull()
    unmount()

    const again = render(<StepGrid job={done} />)
    expect(screen.getByAltText(alt)).toBeInTheDocument()
    expect(again.container.querySelector('.closeup-in')).toBeNull()
  })

  it('puts the prompt numbers in words', () => {
    const prompt = { text: 'heavy rain', negative: '', dropped: ['film grain'], strength: 0.55, scales: [0.72, 0.78, 0.4] }
    render(<StepGrid job={job([step('prompt', 'Prompt', 'done')], { artifacts: { prompt } })} />)
    const card = screen.getByRole('region', { name: 'Prompt, done' })
    expect(card).toHaveTextContent('Change55%')
    expect(card).toHaveTextContent('Keep shapes72%')
    expect(card).toHaveTextContent('Keep layout78%')
    expect(card).toHaveTextContent('Keep colours40%')
    expect(card).toHaveTextContent('Struck out = cut, too long for the model.')
    expect(card).toHaveTextContent('CLIP text') // the tool, as a small tag
  })

  it('turns the finished diffusion count into one line and leaves quick times out', () => {
    const steps = [
      { ...step('depth', 'Distance', 'done'), seconds: 0.4 },
      { ...step('diffusion', 'Diffusion', 'done'), seconds: 9.2 },
    ]
    const prompt = { text: 'rain', negative: '', dropped: [], strength: 0.5, scales: null, work_size: [1024, 576] as [number, number] }
    render(<HowItWasMade job={job(steps, { status: 'done', elapsed_s: 12, diffusion: { step: 30, steps: 30 }, artifacts: { prompt } })} boxes={6} />)
    const diffusion = screen.getByRole('region', { name: 'Diffusion, done' })
    expect(diffusion).toHaveTextContent('30 steps at 1024 × 576 · 9.2 s')
    expect(diffusion).toHaveTextContent('6 label boxes held still')
    expect(diffusion).not.toHaveTextContent('of 30 steps')
    expect(screen.getByRole('region', { name: 'Distance, done' })).not.toHaveTextContent(' s')
    expect(screen.getByText(/12 s · most of it diffusion \(9 s\)/)).toBeInTheDocument()
  })

  it('shows what the label check decided', () => {
    const verification = {
      label_source: 'labels', decision: 'reject', reasons: [], gt_boxes: 6, checkable: 6, baseline: 6, kept: 3, kept_rate: 0.5,
      large_lost: 2, invented: 0, layout_ssim: 0.8, weather_agreement: 0.9, weather_ok: true,
      target_text: 'a photo of a street in heavy rain', objects: [], invented_objects: [],
    } as const
    const result = { image: 'AAAA', meta: {}, verification: { ...verification, reasons: [], objects: [], invented_objects: [] } }
    render(<StepGrid job={job([step('check', 'Label check', 'done')], { status: 'done', result })} />)
    const card = screen.getByRole('region', { name: 'Label check, done' })
    expect(card).toHaveTextContent('Rejected')
    expect(card).toHaveTextContent('3 of 6 objects found again')
    expect(card).toHaveTextContent('weather ✓ heavy rain')
  })
})
