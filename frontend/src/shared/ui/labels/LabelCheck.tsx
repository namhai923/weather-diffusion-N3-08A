import { useState, type ReactNode } from 'react'
import type { Box, Verification } from '../../api/client'
import './LabelCheck.css'

// Generated image with the check's boxes on top: kept (green), lost (red), invented (amber).
// The SVG uses the image's pixel size as its viewBox and the same "contain" fit as the image,
// so source-pixel boxes line up with the picture.
export function CheckedImage({ src, verification }: { src: string; verification?: Verification | null }) {
  const [size, setSize] = useState<{ w: number; h: number } | null>(null)
  const rect = (box: Box, cls: string, key: string, title: string) => (
    <rect
      key={key}
      className={cls}
      x={box[0]}
      y={box[1]}
      width={box[2] - box[0]}
      height={box[3] - box[1]}
    >
      <title>{title}</title>
    </rect>
  )
  return (
    <div className="checked">
      <img
        src={src}
        alt="generated"
        onLoad={(e) => setSize({ w: e.currentTarget.naturalWidth, h: e.currentTarget.naturalHeight })}
      />
      {verification && size && (
        <svg
          className="overlay"
          viewBox={`0 0 ${size.w} ${size.h}`}
          preserveAspectRatio="xMidYMid meet"
          aria-hidden="true"
        >
          {verification.objects.map((o) =>
            rect(o.box, o.kept ? 'kept' : 'lost', `o${o.index}`, `${o.category} (${o.size}) ${o.kept ? 'kept' : 'lost'}`),
          )}
          {verification.invented_objects.map((d, k) =>
            rect(d.box, 'invented', `i${k}`, `new ${d.label} (${d.score.toFixed(2)})`),
          )}
        </svg>
      )}
    </div>
  )
}

const DECISION = {
  pass: { badge: 'Pass', headline: 'All labels still fit' },
  review: { badge: 'Review', headline: 'Have a look before you keep it' },
  reject: { badge: 'Reject', headline: 'Some labels may not fit any more' },
} as const

const RING_R = 48
const RING_C = 2 * Math.PI * RING_R

function Ring({ kept, total, decision }: { kept: number; total: number; decision?: keyof typeof DECISION }) {
  const share = total > 0 ? kept / total : 0
  return (
    <div className="ring">
      <svg width={116} height={116} viewBox="0 0 116 116" aria-hidden="true">
        <circle cx={58} cy={58} r={RING_R} className="ring-track" />
        {total > 0 && (
          <circle
            cx={58}
            cy={58}
            r={RING_R}
            className={`ring-value ${decision ?? ''}`}
            strokeDasharray={`${(share * RING_C).toFixed(1)} ${RING_C.toFixed(1)}`}
            transform="rotate(-90 58 58)"
          />
        )}
      </svg>
      <p className="ring-label">{total > 0 ? `${kept}/${total}` : '–'}</p>
    </div>
  )
}

// Decision, its reasons and the key numbers. The image is kept whatever the decision says;
// the person decides. `actions` are the buttons shown next to it (e.g. "Try another seed").
export function LabelCheck({
  verification,
  error,
  actions,
}: {
  verification?: Verification | null
  error?: string | null
  actions?: ReactNode
}) {
  if (!verification) {
    return (
      <section className="card label-check" aria-label="Label check">
        <Ring kept={0} total={0} />
        <div className="label-check-body">
          <h3>Not checked</h3>
          <p className="muted">{error ?? 'The check did not run.'}</p>
        </div>
        <div className="label-check-actions">{actions}</div>
      </section>
    )
  }
  const v = verification
  const lost = v.objects.filter((o) => !o.kept)
  const reference = v.label_source === 'labels' ? 'labeled objects' : 'objects found on the original'
  return (
    <section className="card label-check" aria-label="Label check">
      <Ring kept={v.kept} total={v.baseline} decision={v.decision} />
      <div className="label-check-body">
        <div className="label-check-head">
          <span className={`badge ${v.decision}`}>{DECISION[v.decision].badge}</span>
          <h3>{DECISION[v.decision].headline}</h3>
        </div>
        {v.baseline > 0 && (
          <p>
            {v.kept} of {v.baseline} {reference} kept
            {v.invented > 0 && ` · ${v.invented} new object(s) without a label`}
          </p>
        )}
        {v.reasons.length > 0 && (
          <ul className="reasons">
            {v.reasons.map((r) => (
              <li key={r}>{r}</li>
            ))}
          </ul>
        )}
        <p className="label-check-foot">
          <span>
            <b>Lost</b> {lost.length > 0 ? lost.map((o) => o.category).join(', ') : 'none'}
          </span>
          {v.weather_agreement !== null && (
            <span>
              <b>Weather</b> {v.weather_agreement.toFixed(2)} for “{v.target_text}”
            </span>
          )}
          <span>
            <b>Layout</b> {v.layout_ssim.toFixed(2)}
          </span>
        </p>
      </div>
      <div className="label-check-actions">{actions}</div>
    </section>
  )
}
