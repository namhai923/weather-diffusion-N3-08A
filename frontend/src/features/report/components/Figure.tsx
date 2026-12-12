import { forwardRef, useState, type CSSProperties } from 'react'
import { useTranslation } from 'react-i18next'
import type { Condition } from '../model/conditions'

const img = (key: string, kind: 'source' | 'd' | 'e' | 'e-boxes') => `/report/${key}-${kind}.webp`
const pct = (v: number | null) => (v == null ? '—' : `${Math.round(v * 100)}%`)

// Figure 1: drag to compare E with the source photo or with D, optionally with the label boxes.
export const BeforeAfter = forwardRef<HTMLElement, { conditions: Condition[]; current: string; onPick: (key: string) => void }>(function BeforeAfter(
  { conditions, current, onPick },
  ref,
) {
  const { t } = useTranslation()
  const [vs, setVs] = useState<'src' | 'd'>('src')
  const [boxes, setBoxes] = useState(false)
  const [split, setSplit] = useState(50)
  const c = conditions.find((x) => x.key === current) ?? conditions[0]
  const [w, h] = c.dimensions
  const vsD = vs === 'd'
  const label = t(`report.conditions.${c.key}.label`)
  return (
    <figure className="rp-card rp-ba" ref={ref} tabIndex={-1}>
      <div className="rp-chips" role="group" aria-label={t('report.figure.pickCondition')}>
        {conditions.map((x) => (
          <button key={x.key} type="button" className="rp-chip" aria-pressed={x.key === c.key} onClick={() => onPick(x.key)}>
            {t(`report.conditions.${x.key}.short`)}
          </button>
        ))}
      </div>
      <div className="rp-ba-tools">
        <div className="rp-ctrl rp-small-ctrl" role="group" aria-label={t('report.figure.compareWith')}>
          <span className="rp-muted">{t('report.figure.compareWith')}</span>
          <button type="button" className="rp-seg" aria-pressed={!vsD} onClick={() => setVs('src')}>
            {t('report.figure.source')}
          </button>
          <button type="button" className="rp-seg" aria-pressed={vsD} onClick={() => setVs('d')}>
            {t('report.figure.versionD')}
          </button>
        </div>
        <label className="rp-tog">
          <input type="checkbox" checked={boxes} onChange={(e) => setBoxes(e.target.checked)} /> {t('report.figure.showBoxes')}
        </label>
      </div>
      <div className="rp-stage" style={{ '--split': `${split}%` } as CSSProperties}>
        <img src={img(c.key, boxes ? 'e-boxes' : 'e')} alt={t('report.figure.altE', { label })} />
        <img className="rp-before" src={img(c.key, vsD ? 'd' : 'source')} alt={vsD ? t('report.figure.altD', { label }) : t('report.figure.altSource', { sample: c.sample })} />
        {boxes && !vsD && (
          <svg className="rp-gt" viewBox={`0 0 ${w} ${h}`} preserveAspectRatio="xMidYMid slice" aria-hidden="true">
            {c.boxes.map(([x1, y1, x2, y2], i) => (
              <rect key={i} x={x1} y={y1} width={x2 - x1} height={y2 - y1} />
            ))}
          </svg>
        )}
        <span className="rp-tag rp-l" style={vsD ? { background: 'var(--d)' } : undefined}>
          {vsD ? 'D' : t('report.figure.source')}
        </span>
        <span className="rp-tag rp-r">E</span>
        <span className="rp-handle" aria-hidden="true" />
        <input type="range" min={0} max={100} value={split} onChange={(e) => setSplit(Number(e.target.value))} aria-label={t('report.figure.drag')} />
      </div>
      <figcaption>
        <b>{t('report.figure.caption', { label })}</b> {t(`report.conditions.${c.key}.story`)}
        <span className="rp-meta">
          {t('report.figure.meta', {
            sample: c.sample,
            dKept: c.sampleD[0],
            dTotal: c.sampleD[1],
            eKept: c.sampleE[0],
            eTotal: c.sampleE[1],
            decision: t(`report.decision.${c.decision}`),
            count: c.n,
            d: pct(c.d.independent),
            e: pct(c.e.independent),
          })}
        </span>
      </figcaption>
    </figure>
  )
})

// Figure 2: every sample, source beside E. A card opens it in figure 1.
export function Gallery({ conditions, current, onPick }: { conditions: Condition[]; current: string; onPick: (key: string) => void }) {
  const { t } = useTranslation()
  return (
    <details className="rp-card rp-gal" open>
      <summary>{t('report.figure.gallery')}</summary>
      <div className="rp-ggrid">
        {conditions.map((c) => (
          <button key={c.key} type="button" className={`rp-gcard${c.key === current ? ' rp-current' : ''}`} onClick={() => onPick(c.key)}>
            <span className="rp-gpair">
              <img src={img(c.key, 'source')} alt="" loading="lazy" />
              <img src={img(c.key, 'e')} alt="" loading="lazy" />
            </span>
            <span className="rp-gname">
              {t(`report.conditions.${c.key}.label`)} <b>{pct(c.e.independent)}</b>
            </span>
          </button>
        ))}
      </div>
    </details>
  )
}
