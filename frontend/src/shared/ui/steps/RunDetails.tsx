import { useEffect, useRef, type CSSProperties } from 'react'
import { DownloadIcon } from '../icons/icons'
import { prefersMotion } from '../motion/prefersMotion'

// The generator's record of one run (the result's meta) and the file name it is saved under,
// the same name as the image ("{stem}_{weather id}_s{seed}").
export type RunRecord = { meta: Record<string, unknown>; name: string }

const text = (v: unknown) => (typeof v === 'string' && v ? v : null)
const num = (v: unknown) => (typeof v === 'number' ? v : null)

// "SG161222/Realistic_Vision_V5.1_noVAE" -> "Realistic Vision 5.1"
function modelName(id: string | null): string {
  if (!id) return 'unknown model'
  if (/realistic_vision_v?([\d.]+)/i.test(id)) return `Realistic Vision ${id.match(/v([\d.]+)/i)?.[1] ?? ''}`.trim()
  if (/stable-diffusion-v1-5/i.test(id)) return 'Stable Diffusion 1.5'
  return id.split('/').pop() ?? id
}

// "depth-anything/Depth-Anything-V2-Base-hf" -> "Depth Anything V2 Base"; "ramp" = no depth model
function depthName(id: string | null): string {
  if (!id) return 'no depth'
  if (id === 'ramp') return 'top-to-bottom ramp (no depth model)'
  const m = id.match(/Depth-Anything-V2-(\w+)/i)
  return m ? `Depth Anything V2 ${m[1]}` : (id.split('/').pop() ?? id)
}

const onDevice = (d: string | null) => (d === 'cuda' ? ' on GPU' : d === 'mps' ? ' on Apple GPU' : d ? ' on CPU' : '')

// box_pin_skipped (meta) in words
const PIN_SKIPPED: Record<string, string> = {
  'no diffusion': 'no diffusion',
  'box_pin=False': 'switched off',
  'no boxes': 'no label boxes',
  lcm: 'fast mode cannot hold boxes',
  'no usable boxes': 'boxes too small to hold',
}

// The facts people check about a run, in words, plus the full record as a .json download.
// The last card of "How it was made" once the image is back.
// How long its rows take to come in (they start after the scroll) and its download arrow to bob
// (H12 in StepGrid.css).
const SHOWN_MS = 2400

// reveal: it came in while the grid showed the job (with `follow`, see StepGrid). If its
// disclosure is open it scrolls itself into view and, once its rows have come in, calls onShown;
// otherwise it calls onShown at once.
export function RunDetails({
  record,
  reveal = false,
  onShown,
}: {
  record: RunRecord
  reveal?: boolean
  onShown?: () => void
}) {
  const card = useRef<HTMLElement>(null)
  const shown = useRef(onShown)
  useEffect(() => {
    shown.current = onShown
  }, [onShown])
  useEffect(() => {
    if (!reveal) return
    const motion = prefersMotion()
    if (!card.current?.closest('details[open]')) return void shown.current?.()
    card.current.scrollIntoView?.({ block: 'nearest', behavior: motion ? 'smooth' : 'auto' })
    const t = setTimeout(() => shown.current?.(), motion ? SHOWN_MS : 0)
    return () => clearTimeout(t)
  }, [reveal])
  const m = record.meta
  const diffusion = m.used_diffusion === true
  const device = text(m.device)
  const seed = num(m.seed)

  // R1: only what no step card shows (size, strength, depth and scene are in their cards);
  // everything exact is in the .json
  const rows: [string, string][] = [
    ['Model', diffusion ? `${modelName(text(m.base_model))}${onDevice(device)}` : `physics preview, no diffusion${onDevice(device)}`],
    ['Seed', seed !== null ? `${seed} (same seed, same image)` : 'none'],
    [
      'Labels held',
      m.box_pin === true
        ? 'boxes held still during diffusion, small ones longer'
        : `not held: ${PIN_SKIPPED[text(m.box_pin_skipped) ?? ''] ?? text(m.box_pin_skipped) ?? 'not used'}`,
    ],
  ]
  if (m.depth_source === 'ramp') rows.push(['Distance', depthName('ramp')])

  const href = `data:application/json;charset=utf-8,${encodeURIComponent(JSON.stringify(m, null, 2))}`
  return (
    <section ref={card} className="step-card done run-details" aria-label="Run details">
      <p className="step-title">Run details</p>
      <dl>
        {rows.map(([k, v], i) => (
          <div key={k} style={{ '--i': i } as CSSProperties}>
            <dt>{k}</dt>
            <dd>{v}</dd>
          </div>
        ))}
      </dl>
      <a className="run-record" href={href} download={`${record.name}.json`}>
        <DownloadIcon />
        Download run record (.json)
      </a>
    </section>
  )
}
