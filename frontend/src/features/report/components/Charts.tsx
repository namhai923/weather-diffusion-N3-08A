import { useState } from 'react'
import { AD_METRICS, CONDITION_METRICS, DECISIONS, formatScore, RUN_AD, type AdMetric, type ConditionMetric } from '../model/benchmark'
import type { Condition } from '../model/conditions'
import { Segments, Tip } from './chartKit'
import { useTip, useWidth } from './useChart'

const ticks = (max: number) => [0, 1, 2, 3, 4].map((i) => (max * i) / 4)
const tickText = (s: string) => s.replace(/\.0+(?=\D|$)/, '')

// Run 1: one bar per method, D in its own colour, the rest grey. One metric at a time.
export function MethodsChart() {
  const [metric, setMetric] = useState<AdMetric>('usefulPerHour')
  const [ref, W] = useWidth<HTMLDivElement>()
  const { tip, show, hide } = useTip()
  const m = AD_METRICS.find((x) => x.id === metric)!
  const rowH = 40
  const top = 6
  const left = 34
  const right = 70
  const H = top + RUN_AD.length * rowH + 22
  const x = (v: number) => left + (v / m.max) * (W - left - right)
  return (
    <div className="rp-card rp-chart-card">
      <Segments label="Chỉ số" options={AD_METRICS} value={metric} onChange={setMetric} />
      <p className="rp-cnote">{m.note}</p>
      <div className="rp-chart" ref={ref} role="img" aria-label={`${m.label}: ${RUN_AD.map((r) => `${r.key} ${m.format(r[metric])}`).join(', ')}`}>
        <svg viewBox={`0 0 ${W} ${H}`} width={W} height={H} aria-hidden="true">
          {ticks(m.max).map((v) => (
            <g key={v}>
              <line x1={x(v)} x2={x(v)} y1={top} y2={H - 20} className="rp-grid" />
              <text x={x(v)} y={H - 5} textAnchor="middle" className="rp-lab">
                {tickText(m.format(v))}
              </text>
            </g>
          ))}
          {RUN_AD.map((r, i) => {
            const y = top + i * rowH + 8
            const h = rowH - 16
            const v = r[metric]
            const w = Math.max(2, x(v) - left)
            const isD = r.key === 'D'
            return (
              <g key={r.key} className="rp-row">
                <text x={4} y={y + h / 2 + 5} fontWeight={900}>
                  {r.key}
                </text>
                <rect x={left} y={y} width={w} height={h} rx={4} fill={isD ? 'var(--d)' : 'var(--other)'} />
                <text x={left + w + 6} y={y + h / 2 + 5} fontWeight={isD ? 700 : 400}>
                  {m.format(v)}
                </text>
                <rect
                  x={0}
                  y={y - 6}
                  width={W}
                  height={rowH}
                  className="rp-hit"
                  onMouseMove={(e) =>
                    show(
                      e,
                      <>
                        <b>Phương pháp {r.key}</b>
                        <br />
                        {m.label}: {m.format(v)}
                        <br />
                        {r.images} ảnh
                      </>,
                    )
                  }
                  onMouseLeave={hide}
                />
              </g>
            )
          })}
        </svg>
      </div>
      <details className="rp-tview">
        <summary>Xem bảng số</summary>
        <div className="rp-table-wrap">
          <table>
            <thead>
              <tr>
                <th />
                <th className="rp-num">Ảnh</th>
                <th className="rp-num">s/ảnh</th>
                <th className="rp-num">Ảnh/giờ</th>
                <th className="rp-num">Dùng được/giờ</th>
                <th className="rp-num">Giữ vật thể</th>
                <th className="rp-num">Đúng thời tiết</th>
                <th className="rp-num">Reject</th>
                <th className="rp-num">KID ×1000</th>
                <th className="rp-num">VRAM đỉnh</th>
              </tr>
            </thead>
            <tbody>
              {RUN_AD.map((r) => (
                <tr key={r.key}>
                  <th>{r.key}</th>
                  <td className="rp-num">{r.images}</td>
                  <td className="rp-num">{r.seconds} s</td>
                  <td className="rp-num">{r.perHour}</td>
                  <td className="rp-num">{r.usefulPerHour}</td>
                  <td className="rp-num">{r.kept}%</td>
                  <td className="rp-num">{r.weather}%</td>
                  <td className="rp-num">{r.reject}%</td>
                  <td className="rp-num">{r.kid.toFixed(2)}</td>
                  <td className="rp-num">{r.vram.toFixed(2)} GB</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </details>
      <Tip tip={tip} />
    </div>
  )
}

// Run 2: one row per condition, a D dot joined to an E dot. A row opens its sample picture.
export function ConditionChart({ conditions, current, onPick }: { conditions: Condition[]; current: string; onPick: (key: string) => void }) {
  const [metric, setMetric] = useState<ConditionMetric>('independent')
  const [ref, W] = useWidth<HTMLDivElement>()
  const { tip, show, hide } = useTip()
  const m = CONDITION_METRICS.find((x) => x.id === metric)!
  const rowH = 30
  const left = Math.min(120, W * 0.3)
  const right = 84
  const top = 4
  const H = top + conditions.length * rowH + 24
  const x = (v: number) => left + (v / m.max) * (W - left - right)
  const f = (v: number | null) => formatScore(v, m.percent)
  return (
    <div className="rp-card rp-chart-card">
      <Segments label="Chỉ số" options={CONDITION_METRICS} value={metric} onChange={setMetric} />
      <div className="rp-legend">
        <span>
          <i className="rp-dot rp-d" />D
        </span>
        <span>
          <i className="rp-dot rp-e" />E
        </span>
        <span className="rp-muted">{m.note}</span>
      </div>
      <div className="rp-chart" ref={ref}>
        <svg viewBox={`0 0 ${W} ${H}`} width={W} height={H} role="group" aria-label={`${m.label} theo điều kiện, D và E`}>
          {ticks(m.max).map((v) => (
            <g key={v}>
              <line x1={x(v)} x2={x(v)} y1={top} y2={H - 20} className="rp-grid" />
              <text x={x(v)} y={H - 5} textAnchor="middle" className="rp-lab">
                {m.percent ? `${Math.round(v * 100)}%` : Math.round(v)}
              </text>
            </g>
          ))}
          {conditions.map((c, i) => {
            const y = top + i * rowH + rowH / 2
            const d = c.d[metric]
            const e = c.e[metric]
            return (
              <g key={c.key} className={`rp-row${c.key === current ? ' rp-current' : ''}`}>
                <rect x={0} y={y - rowH / 2 + 1} width={W} height={rowH - 2} rx={6} className="rp-rowbg" fill="transparent" />
                <text x={6} y={y + 4}>
                  {c.label}
                </text>
                {d == null || e == null ? (
                  <text x={left} y={y + 4} className="rp-lab">
                    không có số
                  </text>
                ) : (
                  <>
                    <line x1={x(d)} x2={x(e)} y1={y} y2={y} stroke="#9a9aa3" strokeWidth={2} />
                    <circle cx={x(d)} cy={y} r={6} fill="var(--d)" stroke="#fff" strokeWidth={2} />
                    <circle cx={x(e)} cy={y} r={6} fill="var(--e)" stroke="#fff" strokeWidth={2} />
                    <text x={W - right + 8} y={y + 4} className="rp-lab">
                      {f(d)} → {f(e)}
                    </text>
                  </>
                )}
                <rect
                  x={0}
                  y={y - rowH / 2}
                  width={W}
                  height={rowH}
                  className="rp-hit"
                  tabIndex={0}
                  role="button"
                  aria-label={`${c.label}: D ${f(d)}, E ${f(e)}. Xem ảnh mẫu`}
                  onClick={() => onPick(c.key)}
                  onKeyDown={(ev) => {
                    if (ev.key !== 'Enter' && ev.key !== ' ') return
                    ev.preventDefault()
                    onPick(c.key)
                  }}
                  onMouseMove={(ev) =>
                    show(
                      ev,
                      <>
                        <b>{c.label}</b> · {c.n} ảnh
                        <br />
                        {m.label}: D {f(d)} → E {f(e)}
                        <br />
                        <span style={{ opacity: 0.75 }}>Bấm để xem ảnh mẫu</span>
                      </>,
                    )
                  }
                  onMouseLeave={hide}
                />
              </g>
            )
          })}
        </svg>
      </div>
      <details className="rp-tview">
        <summary>Xem bảng số</summary>
        <div className="rp-table-wrap">
          <table>
            <thead>
              <tr>
                <th>Điều kiện</th>
                <th className="rp-num">Ảnh</th>
                <th className="rp-num">Giữ vật thể</th>
                <th className="rp-num">Vật thể nhỏ</th>
                <th className="rp-num">Đúng thời tiết</th>
                <th className="rp-num">KID ×1000</th>
              </tr>
            </thead>
            <tbody>
              {conditions.map((c) => (
                <tr key={c.key}>
                  <td>{c.label}</td>
                  <td className="rp-num">{c.n}</td>
                  {(['independent', 'small', 'weather'] as const).map((k) => (
                    <td key={k} className="rp-num">
                      {formatScore(c.d[k], true)} → {formatScore(c.e[k], true)}
                    </td>
                  ))}
                  <td className="rp-num">
                    {formatScore(c.d.kid, false)} → {formatScore(c.e.kid, false)}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </details>
      <Tip tip={tip} />
    </div>
  )
}

const STATES = [
  ['pass', 'Pass'],
  ['review', 'Review'],
  ['reject', 'Reject'],
] as const

// Pass / Review / Reject of the automatic check, one bar each for D and E.
export function DecisionBars() {
  return (
    <div className="rp-stack-chart">
      <div className="rp-slegend">
        {STATES.map(([k, name]) => (
          <span key={k}>
            <i className={`rp-${k}`} />
            {name}
          </span>
        ))}
      </div>
      {(['D', 'E'] as const).map((who) => (
        <div key={who} className="rp-srow">
          <b style={{ background: who === 'D' ? 'var(--d)' : 'var(--e)' }}>{who}</b>
          <div className="rp-sbar">
            {STATES.map(([k, name]) => {
              const v = DECISIONS[who][k]
              return (
                <span key={k} className={`rp-sseg rp-${k}`} style={{ flex: v }} title={`${who} · ${name}: ${v}/50`} aria-label={`${who} ${name} ${v}`}>
                  {v}
                </span>
              )
            })}
          </div>
        </div>
      ))}
    </div>
  )
}
