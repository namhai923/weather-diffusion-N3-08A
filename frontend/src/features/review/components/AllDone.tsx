import type { ReactNode } from 'react'
import { Mascot } from '../../../shared/ui/mascot/Mascot'
import { ConfettiFall } from '../../../shared/ui/motion/Confetti'
import type { ReviewStats } from '../model/review'

const ARCS = ['#f87171', '#ffa34c', '#ffd666', '#4ade80', '#60a5fa']

// Where the picture was, once every image has a call: the mascot under its rainbow, what was
// decided, and what to do next (`children`).
export function AllDone({ stats, celebrate, children }: { stats: ReviewStats; celebrate: boolean; children: ReactNode }) {
  return (
    <section className="card review-card review-empty" aria-label="All reviewed">
      <div className="empty-stage all-done">
        {celebrate && <ConfettiFall />}
        <svg className="rainbow" viewBox="0 0 420 200" fill="none" strokeWidth="11" strokeLinecap="round" aria-hidden="true">
          {ARCS.map((colour, k) => (
            <path
              key={colour}
              stroke={colour}
              style={{ animationDelay: `${k * 0.09}s` }}
              d={`M${20 + k * 13} 195A${190 - k * 13} ${175 - k * 13} 0 0 1 ${400 - k * 13} 195`}
            />
          ))}
        </svg>
        <span className="done-mascot">
          <Mascot size={112} grin />
        </span>
        <h2>All {stats.reviewed} reviewed</h2>
        <p className="muted">
          {stats.keep} kept as is · {stats.fixed} fixed · {stats.dump} dumped
        </p>
        {children}
      </div>
    </section>
  )
}
