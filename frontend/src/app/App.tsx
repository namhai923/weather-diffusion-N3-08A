import { lazy, Suspense, useCallback, useState } from 'react'
import { HashRouter, matchRoutes, Navigate, useLocation, useNavigate } from 'react-router'
import { createReviewQueue, toReviewItem } from '../features/review'
import { SingleView } from '../features/single'
import type { FinishedRun } from '../shared/api/run'
import { createRunTiming } from '../shared/lib/runTiming'
import { Sidebar, Topbar } from './Layout'
import { batchItemPath, PATHS, reviewItemPath, ROUTES, viewOf, type View } from './routes'

// Route-level code splitting: batch and review are loaded on their first visit. Single is the
// landing view, so it is in the main bundle.
const BatchView = lazy(() => import('../features/batch').then((m) => ({ default: m.BatchView })))
const ReviewView = lazy(() => import('../features/review/page').then((m) => ({ default: m.ReviewView })))

export default function App() {
  return (
    <HashRouter>
      <Shell />
    </HashRouter>
  )
}

// The route picks the view; a view is mounted on its first visit and then stays mounted, so a
// batch keeps running (and the single image keeps its photo, settings and result) while another
// view is shown. Item routes open a batch item (#/batch/:key) or a review item (#/review/:id).
// Features never import each other: the shell hands single and batch results to the review queue.
function Shell() {
  const location = useLocation()
  const leaf = matchRoutes(ROUTES, location)?.at(-1)
  const view: View = viewOf(leaf?.route.id) ?? 'single'
  const params = leaf?.params ?? {}
  const navigate = useNavigate()

  const [visited, setVisited] = useState<ReadonlySet<View>>(() => new Set([view]))
  if (!visited.has(view)) setVisited(new Set(visited).add(view))

  // the review item last shown, so going back to #/review shows it again
  const [lastReviewId, setLastReviewId] = useState<string | null>(null)
  if (view === 'review' && params.id && params.id !== lastReviewId) setLastReviewId(params.id)
  const reviewId = view === 'review' ? (params.id ?? lastReviewId) : lastReviewId

  const [timing] = useState(createRunTiming) // one estimate for single and batch
  const [reviewQueue] = useState(() => createReviewQueue()) // saved in this browser
  const sendToReview = useCallback(
    (run: FinishedRun, requested?: boolean) => void reviewQueue.add(toReviewItem(run, requested)),
    [reviewQueue],
  )
  const openBatchItem = useCallback(
    (key: string | null) => navigate(key === null ? PATHS.batch : batchItemPath(key), { replace: true }),
    [navigate],
  )
  const selectReviewItem = useCallback((id: string) => navigate(reviewItemPath(id), { replace: true }), [navigate])

  return (
    <div className="ground">
      <div className="shell">
        <Sidebar reviewQueue={reviewQueue} />
        <div className="view" hidden={view !== 'single'}>
          <SingleView header={<Topbar title="Generate" view={view} />} timing={timing} onSendToReview={sendToReview} />
        </div>
        {visited.has('batch') && (
          <Suspense fallback={null}>
            <div className="view" hidden={view !== 'batch'}>
              <BatchView
                header={<Topbar title="Generate · batch" view={view} />}
                timing={timing}
                onSendToReview={sendToReview}
                onOpenReview={() => navigate(PATHS.review, { replace: true })}
                openKey={view === 'batch' ? (params.key ?? null) : null}
                onOpenItem={openBatchItem}
              />
            </div>
          </Suspense>
        )}
        {visited.has('review') && (
          <Suspense fallback={null}>
            <div className="view" hidden={view !== 'review'}>
              <ReviewView reviewQueue={reviewQueue} active={view === 'review'} currentId={reviewId} onSelect={selectReviewItem} />
            </div>
          </Suspense>
        )}
        {!leaf && <Navigate to={PATHS.single} replace />}
      </div>
    </div>
  )
}
