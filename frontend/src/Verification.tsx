import type { Verification } from './api'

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
        {v.invented > 0 && <span> · YOLO flagged {v.invented} additional detection(s)</span>}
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
      {v.baseline > 0 && (
        <p className="legend">
          <span className="kept">Detected</span> · <span className="lost">Needs a closer look</span>
        </p>
      )}
    </section>
  )
}
