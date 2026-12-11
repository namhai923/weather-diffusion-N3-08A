// The server's replies, for tests that fake fetch: one place to change when the API's
// shapes change (backend app/jobs.py, verify/service.py). Imported only by tests.
import { vi } from 'vitest'
import { pendingJob, type GenerateResult, type Job, type Verification } from './client'

export const json = (body: unknown, status = 200) =>
  new Response(JSON.stringify(body), { status, headers: { 'Content-Type': 'application/json' } })

// A job as GET /api/jobs/{id} returns it: done after 1 s unless fields say otherwise.
export const job = (fields: Partial<Job> = {}): Job => ({ ...pendingJob('preview'), id: 'j1', status: 'done', elapsed_s: 1, ...fields })

// A label check: a pass with both labeled objects kept unless fields say otherwise.
export const verification = (fields: Partial<Verification> = {}): Verification => ({
  label_source: 'labels',
  decision: 'pass',
  reasons: [],
  gt_boxes: fields.baseline ?? 2,
  checkable: fields.baseline ?? 2,
  baseline: 2,
  kept: 2,
  kept_rate: 1,
  large_lost: 0,
  invented: 0,
  layout_ssim: 0.8,
  weather_agreement: 0.9,
  weather_ok: true,
  target_text: 'a rainy street',
  objects: [],
  invented_objects: [],
  ...fields,
})

// The job API answering every POST /api/jobs at once with a finished job. reply: its result,
// or a function of the request's form (one result per photo). fields: the rest of the job.
export function answerJobs(reply: GenerateResult | ((form: FormData) => GenerateResult), fields: Partial<Job> = {}) {
  return vi
    .spyOn(globalThis, 'fetch')
    .mockImplementation(async (_input, init) =>
      json(job({ ...fields, result: typeof reply === 'function' ? reply(init?.body as FormData) : reply }), 202),
    )
}
