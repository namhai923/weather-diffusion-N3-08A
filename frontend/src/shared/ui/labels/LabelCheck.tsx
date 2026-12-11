import { useId, useState, type ReactNode } from 'react'
import type { Box, Verification } from '../../api/client'
import { targetName } from '../../lib/checkText'
import { lostText } from '../../lib/lostText'
import { Confetti } from '../motion/Confetti'
import { useCountUp } from '../motion/useCountUp'
import { HoverTip, InfoIcon } from '../tip/HoverTip'
import './LabelCheck.css'

// An image (the generated one, or the original) with the check's boxes on top: kept (green), lost (red), invented (amber).
// The SVG uses the image's pixel size as its viewBox and the same "contain" fit as the image,
// so source-pixel boxes line up with the picture. `onBox`: the boxes can be clicked (to zoom in).
export function CheckedImage({
  src,
  verification,
  onBox,
  alt = 'generated',
  before = false,
}: {
  src: string
  alt?: string
  verification?: Verification | null
  before?: boolean // the original: the same objects, without what is new on the result
  onBox?: (box: Box, image: { w: number; h: number }) => void
}) {
  const [size, setSize] = useState<{ w: number; h: number } | null>(null)
  const rect = (box: Box, cls: string, key: string, title: string) => (
    <rect
      key={key}
      className={cls}
      x={box[0]}
      y={box[1]}
      width={box[2] - box[0]}
      height={box[3] - box[1]}
      onClick={(e) => {
        if (!onBox || !size) return
        e.stopPropagation()
        onBox(box, size)
      }}
    >
      <title>{title}</title>
    </rect>
  )
  return (
    <div className="checked">
      <img
        src={src}
        alt={alt}
        decoding="sync"
        onLoad={(e) => setSize({ w: e.currentTarget.naturalWidth, h: e.currentTarget.naturalHeight })}
      />
      {verification && size && (
        <svg
          className={`overlay${onBox ? ' pickable' : ''}`}
          viewBox={`0 0 ${size.w} ${size.h}`}
          preserveAspectRatio="xMidYMid meet"
          aria-hidden="true"
        >
          {verification.objects.map((o) =>
            rect(o.box, o.kept ? 'kept' : 'lost', `o${o.index}`, `${o.category} (${o.size}) ${o.kept ? 'kept' : 'lost'}`),
          )}
          {!before && verification.invented_objects.map((d, k) =>
            rect(d.box, 'invented', `i${k}`, `new ${d.label} (${d.score.toFixed(2)})`),
          )}
        </svg>
      )}
    </div>
  )
}

const DECISION = {
  pass: { badge: 'Pass', headline: 'Labels still fit' },
  review: { badge: 'Needs review', headline: 'Have a look before you keep it' },
  reject: { badge: 'Rejected', headline: 'Some labels may not fit any more' },
} as const

// "Pass" / "Needs review" / "Rejected" in the decision's colour.
export function DecisionBadge({ decision }: { decision: keyof typeof DECISION }) {
  return <span className={`badge ${decision}`}>{DECISION[decision].badge}</span>
}

const RING_R = 42
const RING_C = 2 * Math.PI * RING_R

// The kept share as a ring; it draws itself and its number counts up when a check lands.
// `small`: the 52px one on the label check step of "How it was made".
export function Ring({ kept, total, decision, small = false }: { kept: number; total: number; decision?: keyof typeof DECISION; small?: boolean }) {
  const share = total > 0 ? kept / total : 0
  const shown = useCountUp(kept)
  const size = small ? 52 : 104
  return (
    <div className={`ring${small ? ' small' : ''}`}>
      <svg width={size} height={size} viewBox="0 0 104 104" aria-hidden="true">
        <circle cx={52} cy={52} r={RING_R} className="ring-track" />
        {total > 0 && (
          <circle
            cx={52}
            cy={52}
            r={RING_R}
            className={`ring-value ${decision ?? ''}`}
            strokeDasharray={`${(share * RING_C).toFixed(1)} ${RING_C.toFixed(1)}`}
            transform="rotate(-90 52 52)"
          />
        )}
      </svg>
      <p className="ring-label">{total > 0 ? `${shown}/${total}` : '–'}</p>
    </div>
  )
}

// Decision, one line of what happened, and the details behind an ⓘ (the reasons, weather and
// layout scores), as on the polish board. The image is kept whatever the decision says;
// the person decides. `actions` are the buttons shown next to it (e.g. "Try another seed").
// `waiting`: a run is going, the card holds its place dimmed until the new check comes.
// `celebrate`: a pass throws a little confetti (single only, not on every batch image).
export function LabelCheck({
  verification,
  error,
  actions,
  title = 'Not checked',
  waiting = false,
  celebrate = false,
}: {
  verification?: Verification | null
  error?: string | null
  actions?: ReactNode
  title?: string // heading when there is no verification
  waiting?: boolean
  celebrate?: boolean
}) {
  if (!verification) {
    return (
      <section className={`card label-check${waiting ? ' waiting' : ''}`} aria-label="Label check">
        <Ring kept={0} total={0} />
        <div className="label-check-body">
          <h3>{title}</h3>
          {!waiting && <p className="muted">{error ?? 'The check did not run.'}</p>}
        </div>
        <div className="label-check-actions">{actions}</div>
      </section>
    )
  }
  return <Checked v={verification} actions={actions} celebrate={celebrate} />
}

// What the check found in one muted line, and the details behind its ⓘ.
export function CheckLine({ v }: { v: Verification }) {
  const tipId = useId()
  const lost = v.objects.filter((o) => !o.kept)
  const unseen = v.checkable - v.baseline // the detector misses them on the original too
  const unchecked = v.gt_boxes - v.checkable // classes it does not know, e.g. traffic signs
  // the note is short (user: little text): the summary line already says what was kept and lost
  const reference = v.label_source === 'labels' ? 'your labels' : 'objects in the original'
  const target = v.target_text ? targetName(v.target_text) : 'the weather'
  const summary = [
    v.gt_boxes > 0 ? `${v.kept} of ${v.gt_boxes} matched` : 'Nothing to compare',
    lost.length > 0 ? lostText(lost) : null,
    v.invented > 0 ? `${v.invented} new without a label` : null,
  ].filter(Boolean)
  return (
    <div className="label-check-line">
      <span className="label-check-says">{summary.join(' · ')}</span>
      <HoverTip id={tipId} className="label-check-about" label={<InfoIcon label="About this check" />}>
        <dl>
          <dt>Compared with</dt> <dd>{reference}</dd>
          {unseen + unchecked > 0 && (
            <>
              <dt>Not compared</dt>{' '}
              <dd>
                {[unseen > 0 && `${unseen} not found in your photo`, unchecked > 0 && `${unchecked} can't be checked`]
                  .filter(Boolean)
                  .join(', ')}
              </dd>
            </>
          )}
          {v.weather_ok !== null && (
            <>
              <dt>Weather</dt> <dd>{v.weather_ok ? `looks like ${target}` : `doesn't look like ${target}`}</dd>
            </>
          )}
          <dt>Layout</dt> <dd>{Math.round(v.layout_ssim * 100)}% like the original</dd>
        </dl>
      </HoverTip>
    </div>
  )
}

function Checked({ v, actions, celebrate }: { v: Verification; actions?: ReactNode; celebrate: boolean }) {
  return (
    <section className="card label-check" aria-label="Label check">
      <Ring kept={v.kept} total={v.gt_boxes} decision={v.decision} />
      <div className="label-check-body">
        <div className="label-check-head">
          <span className="badge-pop">
            <DecisionBadge decision={v.decision} />
            {celebrate && v.decision === 'pass' && <Confetti />}
          </span>
          <h3>{v.decision === 'pass' && v.kept === v.gt_boxes ? 'All labels still fit' : DECISION[v.decision].headline}</h3>
        </div>
        <CheckLine v={v} />
      </div>
      <div className="label-check-actions">{actions}</div>
    </section>
  )
}
