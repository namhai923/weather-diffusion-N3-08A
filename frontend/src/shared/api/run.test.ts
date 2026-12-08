import { afterEach, describe, expect, it, vi } from 'vitest'
import { DEFAULT_WEATHER } from '../lib/presets'
import type { GenerateResult, JobStep, JobStepId } from './client'
import { job, json } from './fakeServer'
import { failureText, runGeneration, stepSummary, type RunInput, type RunProgress } from './run'

const RESULT: GenerateResult = { image: 'AAAA', meta: {} }

const input = (fields: Partial<RunInput> = {}): RunInput => ({
  file: new File(['x'], 'b1c66a42-6f7d68ca.jpg', { type: 'image/jpeg' }),
  weather: { ...DEFAULT_WEATHER, precipitation: 60 },
  useDiffusion: false,
  labels: [{ box: [1, 2, 30, 40], category: 'car' }],
  ...fields,
})

// The server answers each request with the next reply in the list.
function serve(...replies: Response[]) {
  const mock = vi.spyOn(globalThis, 'fetch')
  for (const r of replies) mock.mockResolvedValueOnce(r)
  return mock
}

afterEach(() => vi.restoreAllMocks())

describe('runGeneration', () => {
  it('starts the job, polls it to the end and reports every state', async () => {
    const fetchMock = serve(
      json(job({ status: 'queued', queue_position: 1 }), 202),
      json(job({ status: 'running', elapsed_s: 1 })),
      json(job({ status: 'done', elapsed_s: 2.5, result: RESULT })),
    )
    const seen: RunProgress[] = []
    const run = await runGeneration(input(), (p) => seen.push(p), 'http://api')

    expect(run.result).toEqual(RESULT)
    expect(run.seconds).toBe(2.5) // the server's working time
    expect(seen.map((p) => p.job.status)).toEqual(['queued', 'queued', 'running', 'done'])
    expect(seen.every((p) => !p.legacy)).toBe(true)
    expect(fetchMock.mock.calls.map((c) => c[0])).toEqual([
      'http://api/api/jobs',
      'http://api/api/jobs/j1',
      'http://api/api/jobs/j1',
    ])
    const body = fetchMock.mock.calls[0][1]?.body as FormData
    expect(JSON.parse(body.get('boxes') as string)).toEqual([{ box: [1, 2, 30, 40], category: 'car' }])
  })

  it('falls back to one plain request on a server without the job API', async () => {
    const fetchMock = serve(json({ detail: 'Not Found' }, 404), json(RESULT))
    const seen: RunProgress[] = []
    const run = await runGeneration(input(), (p) => seen.push(p), 'http://api')

    expect(run.result).toEqual(RESULT)
    expect(seen.at(-1)?.legacy).toBe(true)
    expect(fetchMock.mock.calls[1][0]).toBe('http://api/api/generate')
  })

  it('says the server lost the job when a poll answers 404', async () => {
    serve(json(job({ status: 'running' }), 202), json({ detail: 'no such job' }, 404))
    await expect(runGeneration(input(), () => {}, 'http://api')).rejects.toThrow('the server lost this job')
  })

  it('fails with the job error', async () => {
    serve(json(job({ status: 'running' }), 202), json(job({ status: 'failed', error: 'RuntimeError: out of memory' })))
    await expect(runGeneration(input(), () => {}, 'http://api')).rejects.toThrow('RuntimeError: out of memory')
  })

  it('passes a failed poll on with its message', async () => {
    serve(json(job({ status: 'running' }), 202), json({ detail: 'bad gateway' }, 502))
    const error = await runGeneration(input(), () => {}, 'http://api').catch((e: unknown) => e)
    expect(failureText(error)).toBe('502: bad gateway')
  })
})

describe('stepSummary', () => {
  it('counts the steps the job runs', () => {
    const step = (id: JobStepId, state: JobStep['state']): JobStep => ({ id, label: id, state, seconds: null })
    const steps = [
      step('source', 'done'),
      step('depth', 'done'),
      step('scene', 'running'),
      step('diffusion', 'skipped'), // the preview never runs it: not counted
      step('physics', 'waiting'),
      step('check', 'waiting'),
    ]
    expect(stepSummary(job({ status: 'running', steps }))).toBe('Step 3 of 5')
  })

  it('has nothing to say before the job runs', () => {
    expect(stepSummary(null)).toBeNull()
    expect(stepSummary(job({ status: 'queued' }))).toBeNull()
  })
})
