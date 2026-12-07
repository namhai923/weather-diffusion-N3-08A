import { useState } from 'react'
import type { Box, Verification } from './api'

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

const DECISION_LABEL = { pass: 'Pass', review: 'Needs review', reject: 'Rejected' } as const

// Decision, its reasons and the key numbers. The image is kept whatever the decision says.
export function VerificationPanel({
  verification,
  error,
}: {
  verification?: Verification | null
  error?: string | null
}) {
  if (!verification) {
    return (
      <section className="verification" aria-label="Verification">
        <p className="muted">Not checked{error ? `: ${error}` : ''}</p>
      </section>
    )
  }
  const v = verification
  const reference = v.label_source === 'labels' ? 'labeled objects' : 'objects detected on the original'
  return (
    <section className="verification" aria-label="Verification">
      <p>
        <span className={`badge ${v.decision}`}>{DECISION_LABEL[v.decision]}</span>{' '}
        {v.baseline > 0 && (
          <span>
            {v.kept} of {v.baseline} {reference} kept
          </span>
        )}
        {v.invented > 0 && <span> · {v.invented} new object(s) without a label</span>}
        {v.weather_agreement !== null && (
          <span>
            {' '}
            · weather {v.weather_agreement.toFixed(2)} for “{v.target_text}”
          </span>
        )}
      </p>
      {v.reasons.length > 0 && (
        <ul>
          {v.reasons.map((r) => (
            <li key={r}>{r}</li>
          ))}
        </ul>
      )}
      <p className="legend">
        <span className="kept">kept</span> <span className="lost">lost</span>{' '}
        <span className="invented">new</span>
      </p>
    </section>
  )
}
