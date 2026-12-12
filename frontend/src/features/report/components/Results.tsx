import { useRef, useState, type CSSProperties } from 'react'
import { useTranslation } from 'react-i18next'
import { CONDITIONS } from '../model/conditions'
import { prefersMotion } from '../../../shared/ui/motion/prefersMotion'
import { ConditionChart, DecisionBars, MethodsChart } from './Charts'
import { BeforeAfter, Gallery } from './Figure'

// Name, value and note of each delta are under report.results.deltas.<id>.
const DELTAS: ['good' | 'flat' | 'bad', string][] = [
  ['good', 'kept'],
  ['good', 'small'],
  ['good', 'yolov8l'],
  ['good', 'edges'],
  ['good', 'layout'],
  ['good', 'quality'],
  ['flat', 'weather'],
  ['bad', 'photo'],
  ['bad', 'mismatch'],
]

// E's value is bold where it is better than D's.
const NIGHT: [string, number, number, string, string, boolean][] = [
  ['kept', 35, 50, 'D 35% (7/20)', 'E 50% (10/20)', true],
  ['small', 0, 0, 'D 0/5', 'E 0/5', false],
  ['weather', 80, 100, 'D 4/5', 'E 5/5', true],
]

export function Results() {
  const { t } = useTranslation()
  const [current, setCurrent] = useState(CONDITIONS[0].key)
  const figure = useRef<HTMLElement>(null)
  // A row of the condition chart opens its sample in figure 1 and brings the figure into view.
  const openSample = (key: string) => {
    setCurrent(key)
    figure.current?.scrollIntoView?.({ behavior: prefersMotion() ? 'smooth' : 'auto', block: 'center' })
  }
  return (
    <section id="results">
      <h2>
        <span className="rp-n">4</span>
        {t('report.results.title')}
      </h2>
      <h3 id="results-runs">{t('report.results.runs')}</h3>
      <div className="rp-runs">
        <div className="rp-run">
          <span className="rp-rtag">{t('report.results.run1.tag')}</span>
          <div className="rp-rflow">
            <span className="rp-rk">A</span>
            <span className="rp-rk">B</span>
            <span className="rp-rk">C</span>
            <span className="rp-rk rp-d">D</span>
            <span className="rp-rwin">{t('report.results.run1.pick')}</span>
          </div>
          <ul>
            <li>{t('report.results.run1.i1')}</li>
            <li>{t('report.results.run1.i2')}</li>
            <li>{t('report.results.run1.i3')}</li>
          </ul>
        </div>
        <div className="rp-run">
          <span className="rp-rtag">{t('report.results.run2.tag')}</span>
          <div className="rp-rflow">
            <span className="rp-rk rp-d">D</span>
            <span className="rp-rvs">{t('report.results.run2.vs')}</span>
            <span className="rp-rk rp-e">E</span>
            <span className="rp-rwin">{t('report.results.run2.pick')}</span>
          </div>
          <ul>
            <li>{t('report.results.run2.i1')}</li>
            <li>{t('report.results.run2.i2')}</li>
            <li>{t('report.results.run2.i3')}</li>
          </ul>
        </div>
      </div>
      <p className="rp-callout">{t('report.results.callout')}</p>

      <h3 id="results-ad">{t('report.results.ad')}</h3>
      <MethodsChart />
      <p>{t('report.results.adText')}</p>

      <h3 id="results-de">{t('report.results.de')}</h3>
      <div className="rp-deltas">
        {DELTAS.map(([tone, id]) => (
          <div key={id} className={`rp-delta rp-${tone}`}>
            <span>{t(`report.results.deltas.${id}.name`)}</span>
            <b>{t(`report.results.deltas.${id}.value`)}</b>
            <small>{t(`report.results.deltas.${id}.note`)}</small>
          </div>
        ))}
      </div>
      <div className="rp-card">
        <h4 className="rp-ch">{t('report.results.decisionsTitle')}</h4>
        <DecisionBars />
        <p className="rp-muted rp-small">{t('report.results.decisionsNote')}</p>
      </div>

      <h3 id="results-cond">{t('report.results.cond')}</h3>
      <ConditionChart conditions={CONDITIONS} current={current} onPick={openSample} />
      <p className="rp-muted">{t('report.results.condHint')}</p>
      <BeforeAfter ref={figure} conditions={CONDITIONS} current={current} onPick={setCurrent} />
      <Gallery conditions={CONDITIONS} current={current} onPick={openSample} />

      <h3 id="results-night">{t('report.results.night')}</h3>
      <div className="rp-mini">
        {NIGHT.map(([id, d, e, dText, eText, better]) => (
          <div key={id} className="rp-mrow">
            <span>{t(`report.results.nightRows.${id}`)}</span>
            <span className="rp-bars">
              <i className="rp-b rp-d" style={{ '--v': `${d}%` } as CSSProperties} />
              <i className="rp-b rp-e" style={{ '--v': `${e}%` } as CSSProperties} />
            </span>
            <span className="rp-mv">
              {dText} → {better ? <b>{eText}</b> : eText}
            </span>
          </div>
        ))}
      </div>
      <p className="rp-muted">{t('report.results.nightNote')}</p>
    </section>
  )
}
