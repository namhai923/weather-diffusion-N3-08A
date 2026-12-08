import { useState } from 'react'
import { Link, NavLink, useNavigate } from 'react-router'
import { Logo, NavIcon } from '../shared/ui/icons'
import { inQueue, useReviewQueue, type ReviewQueue } from '../features/review'
import { PATHS, type View } from './routes'

const FOLDED_KEY = 'weathergen.sidebar.folded'

function readFolded(): boolean {
  try {
    return localStorage.getItem(FOLDED_KEY) === '1'
  } catch {
    return false
  }
}

// Left column: logo, the studio views and the review queue (with its to-do count).
// On a computer it folds to icons only; the choice is remembered in this browser.
export function Sidebar({ reviewQueue }: { reviewQueue: ReviewQueue }) {
  const { items } = useReviewQueue(reviewQueue)
  const [folded, setFolded] = useState(readFolded)
  function toggle() {
    const next = !folded
    setFolded(next)
    try {
      localStorage.setItem(FOLDED_KEY, next ? '1' : '0')
    } catch {
      // private window or blocked storage: the choice lasts until reload
    }
  }
  const todo = items.filter((i) => !i.decision && inQueue(i, false)).length
  const item = (v: View, label: string, icon: 'generate' | 'batch' | 'review', count?: number) => (
    <NavLink
      className={({ isActive }) => `nav-item${isActive ? ' active' : ''}`}
      to={PATHS[v]}
      end={v === 'single'}
      replace
      title={folded ? label : undefined}
    >
      <NavIcon name={icon} />
      <span className="nav-label">{label}</span>
      {count ? (
        <span className="nav-count" aria-label={`${count} to review`}>
          {count}
        </span>
      ) : null}
    </NavLink>
  )
  return (
    <nav className={`sidebar${folded ? ' folded' : ''}`} aria-label="Main">
      <Link className="brand" to={PATHS.single} replace aria-label="WeatherGen">
        <Logo />
        <span>WeatherGen</span>
      </Link>
      <div className="nav-group">
        <p className="nav-heading">Studio</p>
        {item('single', 'Generate', 'generate')}
        {item('batch', 'Batch', 'batch')}
      </div>
      <div className="nav-group">
        <p className="nav-heading">Review</p>
        {item('review', 'Review queue', 'review', todo)}
      </div>
      <button
        type="button"
        className="nav-item sidebar-toggle"
        aria-label={folded ? 'Show the menu' : 'Fold the menu'}
        title={folded ? 'Show the menu' : undefined}
        aria-expanded={!folded}
        onClick={toggle}
      >
        <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
          <rect x="3" y="4" width="18" height="16" rx="3" />
          <path d="M9 4v16M16 10l-2 2 2 2" />
        </svg>
        <span className="nav-label">Fold menu</span>
      </button>
    </nav>
  )
}

// Title and the Single / Batch switch at the top of the main column.
export function Topbar({ title, view }: { title: string; view: View }) {
  const navigate = useNavigate()
  const onView = (v: View) => navigate(PATHS[v], { replace: true })
  return (
    <header className="topbar">
      <h1>{title}</h1>
      <div className="mode-switch" role="group" aria-label="Mode">
        <button type="button" aria-pressed={view === 'single'} onClick={() => onView('single')}>
          Single
        </button>
        <button type="button" aria-pressed={view === 'batch'} onClick={() => onView('batch')}>
          Batch
        </button>
      </div>
    </header>
  )
}
