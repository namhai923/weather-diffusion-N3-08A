import { Trans, useTranslation } from 'react-i18next'
import { MoodIcon, WeatherIcon } from '../../../shared/ui/icons/icons'
import { Bump } from '../../../shared/ui/motion/Bump'
import { ConfettiFall } from '../../../shared/ui/motion/Confetti'
import { useCountUp } from '../../../shared/ui/motion/useCountUp'
import { formatDuration } from '../../../shared/lib/runTiming'
import { isFinished, summarize, type BatchItem } from '../model/batch'
import type { BatchRun, RunState } from '../model/batchRun'
import { jobShare, perHour, type Filter } from '../model/progress'

// their words are under batch.tiles.<id> (name, note)
const TILES = [
  { id: 'pass', mood: 'done' },
  { id: 'review', mood: 'warn' },
  { id: 'reject', mood: 'error' },
] as const

// How the batch is doing: how many are back, a bar in the colours of the check's calls, the pace,
// and one tile per call that also filters the photos. Its buttons are the batch's: pause and
// cancel while it runs, download and review once it is over.
export function BatchProgress({
  items,
  state,
  elapsed,
  perImage,
  celebrate,
  filter,
  onFilter,
  batch,
  onDownload,
  onOpenReview,
}: {
  items: BatchItem[]
  state: RunState
  elapsed: number // seconds so far
  perImage: number // seconds per image, the two in flight taken together
  celebrate: boolean // the batch just ended in front of the person: confetti
  filter: Filter
  onFilter: (filter: Filter) => void
  batch: BatchRun
  onDownload: () => void
  onOpenReview?: () => void
}) {
  const { t } = useTranslation()
  const sum = summarize(items)
  const total = items.length
  const finished = items.filter(isFinished).length
  const cancelled = items.filter((i) => i.status === 'cancelled').length
  const over = state === 'finished'
  const toReview = sum.review + sum.reject
  const called = sum.pass + toReview
  const width = (n: number) => ({ width: `${(n / total) * 100}%` })
  const inWork = items.reduce((n, i) => n + (i.status === 'running' ? jobShare(i.job) : 0), 0)
  const { look } = items[0]
  const pace = [
    over
      ? t('batch.progress.took', { time: formatDuration(elapsed) })
      : t('batch.progress.left', { time: formatDuration((total - finished) * perImage) }),
    t('batch.progress.perHour', { rate: perHour(perImage) }),
    sum.failed > 0 && t('batch.progress.failed', { n: sum.failed }),
    cancelled > 0 && t('batch.progress.cancelled', { n: cancelled }),
  ].filter(Boolean)
  return (
    <section className={`card progress-card${state === 'paused' ? ' paused' : ''}`} aria-label={t('batch.progress.region')}>
      <div className="progress-head">
        <h3 className="progress-count">
          {over && sum.done === total ? (
            t('batch.progress.allDone', { total })
          ) : (
            <Trans
              i18nKey={state === 'paused' ? 'batch.progress.pausedAt' : 'batch.progress.countDone'}
              values={{ n: over ? sum.done : finished, total }}
              components={{ num: <Bump value={over ? sum.done : finished} /> }}
            />
          )}
          <span className="batch-look">
            <WeatherIcon name={look.icon} size={24} />
            {look.label}
          </span>
        </h3>
        <div className="batch-actions">
          {over ? (
            <>
              <button type="button" className="secondary" disabled={sum.done === 0} onClick={onDownload}>
                {t('batch.progress.download', { n: sum.done })}
              </button>
              {onOpenReview && sum.done > 0 && (
                <button type="button" className={toReview > 0 ? 'primary' : 'secondary'} onClick={onOpenReview}>
                  {toReview > 0 ? t('batch.progress.review', { count: toReview }) : t('batch.progress.openReview')}
                </button>
              )}
            </>
          ) : (
            <>
              <button type="button" className="secondary" onClick={state === 'paused' ? batch.resume : batch.pause}>
                {state === 'paused' ? t('batch.progress.resume') : t('batch.progress.pause')}
              </button>
              <button
                type="button"
                className="secondary cancel-rest"
                disabled={!items.some((i) => i.status === 'waiting')}
                onClick={batch.cancelRest}
              >
                {t('batch.progress.cancelRest')}
              </button>
            </>
          )}
        </div>
      </div>
      <div
        className="run-bar"
        role="progressbar"
        aria-label={t('batch.progress.region')}
        aria-valuemin={0}
        aria-valuemax={100}
        aria-valuenow={Math.round((finished / total) * 100)}
      >
        <i className="pass" style={width(sum.pass)} />
        <i className="review" style={width(sum.review)} />
        <i className="reject" style={width(sum.reject)} />
        <i className="other" style={width(finished - called)} />
        <i className="work" style={width(inWork)} />
      </div>
      <p className="muted progress-pace">{pace.join(' · ')}</p>
      <div className="summary" role="group" aria-label={t('batch.progress.results')}>
        {TILES.map((tile) => (
          <button
            key={tile.id}
            type="button"
            className={`summary-tile tone-${tile.id}`}
            aria-pressed={filter === tile.id}
            disabled={sum[tile.id] === 0 && filter !== tile.id}
            title={filter === tile.id ? t('batch.progress.showAll') : t('batch.progress.showOnly')}
            onClick={() => onFilter(filter === tile.id ? 'all' : tile.id)}
          >
            <MoodIcon mood={tile.mood} size={28} />
            <span>
              <b>{sum[tile.id]}</b>{' '}
              {t(`batch.tiles.${tile.id}.name`)}
              <small>{t(`batch.tiles.${tile.id}.note`)}</small>
            </span>
          </button>
        ))}
        <KeptTile kept={sum.kept} total={sum.baseline} />
      </div>
      {celebrate && <ConfettiFall />}
    </section>
  )
}

const RING_R = 17
const RING_C = 2 * Math.PI * RING_R

// The share of labels kept, as a ring that draws while images come back.
function KeptTile({ kept, total }: { kept: number; total: number }) {
  const { t } = useTranslation()
  const share = total > 0 ? kept / total : 0
  const shown = useCountUp(Math.round(share * 100), 700, 'last')
  return (
    <div className="summary-tile tone-kept">
      <svg className="kept-ring" width={42} height={42} viewBox="0 0 42 42" aria-hidden="true">
        <circle cx={21} cy={21} r={RING_R} />
        {total > 0 && (
          <circle className="value" cx={21} cy={21} r={RING_R} strokeDasharray={RING_C} strokeDashoffset={RING_C * (1 - share)} />
        )}
      </svg>
      <span>
        <b>{total > 0 ? `${shown}%` : '–'}</b>
        <small>{total > 0 ? t('batch.progress.keptOf', { kept, total }) : t('batch.progress.kept')}</small>
      </span>
    </div>
  )
}
