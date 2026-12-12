import { useEffect, useRef, type CSSProperties } from 'react'
import { useTranslation } from 'react-i18next'
import i18n from '../../i18n/i18n'
import { DownloadIcon } from '../icons/icons'
import { prefersMotion } from '../motion/prefersMotion'

// The generator's record of one run (the result's meta) and the file name it is saved under,
// the same name as the image ("{stem}_{weather id}_s{seed}").
export type RunRecord = { meta: Record<string, unknown>; name: string }

const text = (v: unknown) => (typeof v === 'string' && v ? v : null)
const num = (v: unknown) => (typeof v === 'number' ? v : null)

// "SG161222/Realistic_Vision_V5.1_noVAE" -> "Realistic Vision 5.1"
function modelName(id: string | null): string {
  if (!id) return i18n.t('steps.runDetails.unknownModel')
  if (/realistic_vision_v?([\d.]+)/i.test(id)) return `Realistic Vision ${id.match(/v([\d.]+)/i)?.[1] ?? ''}`.trim()
  if (/stable-diffusion-v1-5/i.test(id)) return 'Stable Diffusion 1.5'
  return id.split('/').pop() ?? id
}

// "depth-anything/Depth-Anything-V2-Base-hf" -> "Depth Anything V2 Base"; "ramp" = no depth model
function depthName(id: string | null): string {
  if (!id) return i18n.t('steps.runDetails.noDepth')
  if (id === 'ramp') return i18n.t('steps.runDetails.ramp')
  const m = id.match(/Depth-Anything-V2-(\w+)/i)
  return m ? `Depth Anything V2 ${m[1]}` : (id.split('/').pop() ?? id)
}

// "Realistic Vision 5.1 on GPU"; without a device just `what`
const onDevice = (what: string, d: string | null) =>
  d === 'cuda'
    ? i18n.t('steps.runDetails.onGpu', { what })
    : d === 'mps'
      ? i18n.t('steps.runDetails.onAppleGpu', { what })
      : d
        ? i18n.t('steps.runDetails.onCpu', { what })
        : what

// box_pin_skipped (meta) in words
// (the meta's values are the keys; their words are in steps.runDetails.pinSkipped)
const PIN_SKIPPED: Record<string, string> = {
  'no diffusion': 'noDiffusion',
  'box_pin=False': 'off',
  'no boxes': 'noBoxes',
  lcm: 'lcm',
  'no usable boxes': 'noUsableBoxes',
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
  const { t } = useTranslation()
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
    const timer = setTimeout(() => shown.current?.(), motion ? SHOWN_MS : 0)
    return () => clearTimeout(timer)
  }, [reveal])
  const m = record.meta
  const diffusion = m.used_diffusion === true
  const device = text(m.device)
  const seed = num(m.seed)

  // R1: only what no step card shows (size, strength, depth and scene are in their cards);
  // everything exact is in the .json
  const skipped = text(m.box_pin_skipped)
  const skippedKey = PIN_SKIPPED[skipped ?? '']
  const rows: [string, string][] = [
    [
      t('steps.runDetails.model'),
      onDevice(diffusion ? modelName(text(m.base_model)) : t('steps.runDetails.physicsPreview'), device),
    ],
    [t('steps.runDetails.seed'), seed !== null ? t('steps.runDetails.seedValue', { seed }) : t('steps.runDetails.none')],
    [
      t('steps.runDetails.labelsHeld'),
      m.box_pin === true
        ? t('steps.runDetails.held')
        : t('steps.runDetails.notHeld', {
            why: skippedKey ? t(`steps.runDetails.pinSkipped.${skippedKey}`) : (skipped ?? t('steps.runDetails.notUsed')),
          }),
    ],
  ]
  if (m.depth_source === 'ramp') rows.push([t('steps.runDetails.distance'), depthName('ramp')])

  const href = `data:application/json;charset=utf-8,${encodeURIComponent(JSON.stringify(m, null, 2))}`
  return (
    <section ref={card} className="step-card done run-details" aria-label={t('steps.runDetails.title')}>
      <p className="step-title">{t('steps.runDetails.title')}</p>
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
        {t('steps.runDetails.download')}
      </a>
    </section>
  )
}
