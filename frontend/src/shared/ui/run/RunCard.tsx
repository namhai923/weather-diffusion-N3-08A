// The run card of single and batch: the real-diffusion switch (what it means is in its ⓘ), the
// seed (with a button for a new random one, which rolls the number in) and the view's own
// hints, button and error (children). The time estimate rides in the button: children get it
// as `eta` (visible, hidden from screen readers) and `etaId` (the button's description).
import { useId, useState, type ReactNode } from 'react'
import { useTranslation } from 'react-i18next'
import type { Estimate } from '../../lib/runTiming'
import { formatDuration } from '../../lib/runTiming'
import { RerollIcon } from '../icons/icons'
import { prefersMotion } from '../motion/prefersMotion'
import { DiffusionSwitch } from './DiffusionSwitch'

const randomSeed = () => Math.floor(Math.random() * 1_000_000)

export function RunCard({
  label,
  useDiffusion,
  onUseDiffusion,
  estimate,
  photos = 1,
  seed,
  onSeed,
  note,
  children,
}: {
  label: string
  useDiffusion: boolean
  onUseDiffusion: (on: boolean) => void
  estimate: Estimate // per image
  photos?: number // how many images the run makes; 0 shows the time per photo
  seed: number
  onSeed: (seed: number) => void
  note?: string // above the button, e.g. what a run costs
  children: (eta: ReactNode, etaId: string) => ReactNode
}) {
  const { t } = useTranslation()
  const perImage = estimate.seconds
  const seedId = useId()
  const etaId = useId()
  const [rolls, setRolls] = useState(0) // new random seeds asked for: each one rolls the number in
  // the number a re-roll replaced: it rolls up and out above the new one, like a counter
  const [rolledOut, setRolledOut] = useState<number | null>(null)
  const duration = formatDuration(Math.max(1, photos) * perImage)
  const time = photos === 0 ? t('run.etaPerPhoto', { duration }) : t('run.eta', { duration })
  const eta = (
    <span className="eta" aria-hidden="true" title={estimate.note}>
      {time}
    </span>
  )
  return (
    <section className="card run-card pinned" aria-label={label}>
      <DiffusionSwitch on={useDiffusion} onChange={onUseDiffusion} />
      <div className="seed-row">
        {/* a plain name, not a <label>: a click beside the box does not focus it */}
        <span id={seedId}>{t('run.seed')}</span>
        <div className="seed-box">
          {rolledOut !== null && (
            <span key={`out${rolls}`} className="seed-out" aria-hidden="true" onAnimationEnd={() => setRolledOut(null)}>
              {rolledOut}
            </span>
          )}
          <input
            key={rolls}
            className={rolls ? 'rolled' : undefined}
            aria-labelledby={seedId}
            type="number"
            min={0}
            value={seed}
            onChange={(e) => onSeed(Number(e.target.value))}
          />
          <button
            type="button"
            aria-label={t('run.newSeed')}
            title={t('run.newSeed')}
            onClick={() => {
              setRolls((n) => n + 1)
              setRolledOut(prefersMotion() ? seed : null)
              onSeed(randomSeed())
            }}
          >
            <span key={rolls} className={rolls ? 'reroll-spin' : undefined}>
              <RerollIcon />
            </span>
          </button>
        </div>
      </div>
      <span id={etaId} className="visually-hidden">
        {photos > 1
          ? t('run.estimatedMany', { time, photos, seconds: Math.round(perImage), note: estimate.note })
          : t('run.estimated', { time, note: estimate.note })}
      </span>
      {note && <p className="credits-note">{note}</p>}
      {children(eta, etaId)}
    </section>
  )
}
