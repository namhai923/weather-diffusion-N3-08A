import { Fragment } from 'react'
import { Trans, useTranslation } from 'react-i18next'
import { StepTabs } from './Tabs'

// The report's text sections, under report.* in the translation files. Numbers come from the two
// benchmark runs (README, Benchmark results).

const STATS = [
  ['kept', '90.4%'],
  ['small', '79.4%'],
  ['reject', '5 / 50'],
  ['perHour', '82.7'],
] as const

export function Summary() {
  const { t } = useTranslation()
  return (
    <section id="summary" className="rp-hero-s">
      <p className="rp-kicker">{t('report.summary.kicker')}</p>
      <h1>{t('report.summary.title')}</h1>
      <p className="rp-lead">{t('report.summary.lead')}</p>
      <div className="rp-stats">
        {STATS.map(([id, value]) => (
          <div key={id} className="rp-stat">
            <b>{value}</b>
            <span>{t(`report.summary.stats.${id}.label`)}</span>
            <small>
              <Trans i18nKey={`report.summary.stats.${id}.delta`} components={{ up: <i className="rp-up" /> }} />
            </small>
          </div>
        ))}
      </div>
      <p className="rp-fine">{t('report.summary.fine')}</p>
    </section>
  )
}

const FLOW = ['source', 'weathergen', 'output', 'check', 'reviewer'] as const
const WHY_NOT = ['labels', 'phantom', 'control', 'hardware'] as const

export function Problem() {
  const { t } = useTranslation()
  return (
    <section id="problem">
      <h2>
        <span className="rp-n">1</span>
        {t('report.problem.title')}
      </h2>
      <p>{t('report.problem.intro')}</p>
      <div className="rp-flow" aria-label={t('report.problem.flowLabel')}>
        {FLOW.map((id, i) => (
          <Fragment key={id}>
            {i > 0 && (
              <span className="rp-farrow" aria-hidden="true">
                →
              </span>
            )}
            <div className={`rp-fbox${i === 1 ? ' rp-hl' : ''}`}>
              <b>{t(`report.problem.flow.${id}.title`)}</b>
              <span>{t(`report.problem.flow.${id}.sub`)}</span>
            </div>
          </Fragment>
        ))}
      </div>
      <div className="rp-two">
        <div className="rp-card">
          <h3>{t('report.problem.whyNot.title')}</h3>
          <ul className="rp-ico rp-bad">
            {WHY_NOT.map((id) => (
              <li key={id}>
                <Trans i18nKey={`report.problem.whyNot.${id}`} components={{ b: <b /> }} />
              </li>
            ))}
          </ul>
        </div>
        <div className="rp-card">
          <h3>{t('report.problem.metrics.title')}</h3>
          <ol className="rp-metrics">
            {(['kept', 'perHour'] as const).map((id) => (
              <li key={id}>
                <b>{t(`report.problem.metrics.${id}.title`)}</b>
                <span>{t(`report.problem.metrics.${id}.sub`)}</span>
              </li>
            ))}
          </ol>
          <p className="rp-muted">{t('report.problem.metrics.note')}</p>
        </div>
      </div>
    </section>
  )
}

const METHODS = ['A', 'B', 'C', 'D', 'E'] as const

export function Method() {
  const { t } = useTranslation()
  return (
    <section id="method">
      <h2>
        <span className="rp-n">2</span>
        {t('report.method.title')}
      </h2>
      <p>
        <Trans i18nKey="report.method.intro" components={{ b: <b /> }} />
      </p>
      <StepTabs
        label={t('report.method.tabs')}
        initial="E"
        listClass="rp-mline"
        tabClass="rp-mstep"
        panelClass="rp-mpanel"
        items={METHODS.map((k) => ({
          id: k,
          className: 'DE'.includes(k) ? 'rp-chosen' : undefined,
          tab: (
            <>
              <span className="rp-mk">{k}</span>
              <span className="rp-ms">{t(`report.method.methods.${k}.short`)}</span>
            </>
          ),
          panel: (
            <>
              <div>
                <h4>{t('report.method.idea')}</h4>
                <p>{t(`report.method.methods.${k}.idea`)}</p>
              </div>
              <div>
                <h4>{'DE'.includes(k) ? t('report.method.result') : t('report.method.limit')}</h4>
                <p>{t(`report.method.methods.${k}.result`)}</p>
              </div>
            </>
          ),
        }))}
      />
    </section>
  )
}

const STEPS = ['prompt', 'depth', 'background', 'diffusion', 'physics'] as const
const APPS = ['single', 'batch', 'review', 'audit'] as const
const APP_TAGS = { code: <code />, kbd: <kbd /> }

export function Architecture() {
  const { t } = useTranslation()
  return (
    <section id="arch">
      <h2>
        <span className="rp-n">3</span>
        {t('report.arch.title')}
      </h2>
      <h3 id="arch-pipeline">{t('report.arch.pipeline')}</h3>
      <p className="rp-muted">{t('report.arch.pipelineHint')}</p>
      <StepTabs
        label={t('report.arch.stepsLabel')}
        initial="3"
        listClass="rp-pline"
        tabClass="rp-pstep"
        panelClass="rp-ppanel"
        items={STEPS.map((step, i) => {
          const name = t(`report.arch.steps.${step}.name`)
          return {
            id: String(i),
            tab: (
              <>
                <span className="rp-pn">{i + 1}</span>
                <span className="rp-pname">{name}</span>
                <span className="rp-ptool">{t(`report.arch.steps.${step}.tool`)}</span>
              </>
            ),
            panel: (
              <>
                <b>
                  {i + 1}. {name}.
                </b>{' '}
                {t(`report.arch.steps.${step}.body`)}
              </>
            ),
          }
        })}
      />
      <h3 id="arch-system">{t('report.arch.system')}</h3>
      <div className="rp-sys">
        <div className="rp-sbox">
          <span className="rp-stag">{t('report.arch.sys.frontend.tag')}</span>
          <b>React + Vite + TypeScript</b>
          <span>Vercel</span>
          <p>{t('report.arch.sys.frontend.body')}</p>
        </div>
        <div className="rp-slink" aria-hidden="true">
          <span>Job API</span>⇄<span>{t('report.arch.sys.jobLink')}</span>
        </div>
        <div className="rp-sbox">
          <span className="rp-stag">{t('report.arch.sys.gpu.tag')}</span>
          <b>FastAPI + Modal serverless</b>
          <span>{t('report.arch.sys.gpu.host')}</span>
          <p>{t('report.arch.sys.gpu.body')}</p>
        </div>
        <div className="rp-slink" aria-hidden="true">
          <span>{t('report.arch.sys.eachImage')}</span>→<span>{t('report.arch.sys.scoreLabels')}</span>
        </div>
        <div className="rp-sbox">
          <span className="rp-stag">{t('report.arch.sys.verify.tag')}</span>
          <b>YOLO + Hungarian + OpenCLIP</b>
          <span>backend/verify</span>
          <p>{t('report.arch.sys.verify.body')}</p>
        </div>
      </div>
      <h3 id="arch-app">{t('report.arch.app.title')}</h3>
      <div className="rp-apps">
        {APPS.map((id) => (
          <div key={id} className="rp-card rp-app">
            <h4>{t(`report.arch.app.${id}.title`)}</h4>
            <p>
              <Trans i18nKey={`report.arch.app.${id}.body`} components={APP_TAGS} />
            </p>
          </div>
        ))}
      </div>
    </section>
  )
}

const LIMITS = ['naturalness', 'weatherCheck', 'nightToDay', 'speed', 'sample'] as const

export function Limits() {
  const { t } = useTranslation()
  return (
    <section id="limits">
      <h2>
        <span className="rp-n">5</span>
        {t('report.limits.title')}
      </h2>
      <div className="rp-lims">
        {LIMITS.map((id) => (
          <div key={id} className="rp-lim">
            <b className="rp-lnum">{t(`report.limits.items.${id}.num`)}</b>
            <h4>{t(`report.limits.items.${id}.title`)}</h4>
            <p>{t(`report.limits.items.${id}.body`)}</p>
          </div>
        ))}
      </div>
    </section>
  )
}

const FEAS = ['cost', 'throughput', 'quality', 'deploy'] as const

export function Feasibility() {
  const { t } = useTranslation()
  return (
    <section id="feasibility">
      <h2>
        <span className="rp-n">6</span>
        {t('report.feasibility.title')}
      </h2>
      <div className="rp-feas">
        {FEAS.map((id) => (
          <div key={id} className="rp-card rp-f">
            <h4>{t(`report.feasibility.${id}.title`)}</h4>
            <p>
              <Trans i18nKey={`report.feasibility.${id}.body`} components={{ code: <code /> }} />
            </p>
          </div>
        ))}
      </div>
      <div className="rp-two">
        {(
          [
            ['chosen', 'rp-choose'],
            ['rejected', 'rp-reject'],
          ] as const
        ).map(([id, cls]) => (
          <div key={id} className={`rp-card ${cls}`}>
            <h4>{t(`report.feasibility.${id}.title`)}</h4>
            {(['p1', 'p2'] as const).map((p) => (
              <p key={p}>
                <Trans i18nKey={`report.feasibility.${id}.${p}`} components={{ b: <b /> }} />
              </p>
            ))}
          </div>
        ))}
      </div>
    </section>
  )
}

const ROAD = ['short', 'mid', 'long'] as const

// Wrap the file and module names in <code>, as the rest of the report does.
const withCode = (s: string) => s.split(/(decisions\.csv|modal\.Dict)/).map((part, i) => (i % 2 ? <code key={i}>{part}</code> : part))

export function Roadmap() {
  const { t } = useTranslation()
  return (
    <section id="roadmap">
      <h2>
        <span className="rp-n">7</span>
        {t('report.roadmap.title')}
      </h2>
      <ol className="rp-road">
        {ROAD.map((id) => (
          <li key={id}>
            <span className="rp-rp">{t(`report.roadmap.${id}.when`)}</span>
            <h4>{t(`report.roadmap.${id}.title`)}</h4>
            <ul>
              {(['i1', 'i2', 'i3'] as const).map((item) => (
                <li key={item}>{withCode(t(`report.roadmap.${id}.${item}`))}</li>
              ))}
            </ul>
          </li>
        ))}
      </ol>
    </section>
  )
}
