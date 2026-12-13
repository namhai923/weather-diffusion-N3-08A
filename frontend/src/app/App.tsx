import { lazy, Suspense, useCallback, useEffect, useLayoutEffect, useRef, useState } from 'react'
import { BrowserRouter, Navigate, useLocation, useNavigate } from 'react-router'
import { LANDING_SECTIONS } from '../features/landing'
import type { HandedPhoto } from '../features/single'
import { prefersMotion } from '../shared/ui/motion/prefersMotion'
import { installRipple } from '../shared/ui/motion/ripple'
import { SiteFooter } from '../shared/ui/siteFooter/SiteFooter'
import { SiteHeader } from '../shared/ui/siteHeader/SiteHeader'
import { APP, isAppPath, LANDING, legacyHashPath, PATHS, REPORT } from './routes'

// Route-level code splitting: the landing page, the report and the app are separate chunks, so a
// visitor to one page does not download the others first.
const loadShell = () => import('./Shell')
const Shell = lazy(loadShell)

// The two site pages outside the app. Loaded once, then rendered directly (no Suspense), so a
// switch between them can wait for the new page's code and swap in one step.
type LandingPage = (typeof import('../features/landing/page'))['LandingPage']
type ReportPage = (typeof import('../features/report/page'))['ReportPage']
type SitePage = 'landing' | 'report'
const loaded: { landing?: LandingPage; report?: ReportPage } = {}
const loading: Partial<Record<SitePage, Promise<unknown>>> = {}
function loadPage(page: SitePage): Promise<unknown> {
  loading[page] ??=
    page === 'landing'
      ? import('../features/landing/page').then((m) => (loaded.landing = m.LandingPage))
      : import('../features/report/page').then((m) => (loaded.report = m.ReportPage))
  return loading[page]
}
const pageOf = (path: string): SitePage | null => (path === LANDING ? 'landing' : path === REPORT ? 'report' : null)

export default function App() {
  useEffect(() => installRipple(), []) // pressed buttons ripple from the pointer
  return (
    <BrowserRouter>
      <Root />
    </BrowserRouter>
  )
}

// / is the landing page, /report the technical report, /app/* the app. The two site pages share
// one top bar and one foot, rendered here so it stays put when they switch. Once opened, the app stays mounted
// (hidden) while a site page is shown, so a running batch, the single image and the review queue
// survive a trip away and back. Any other path goes to the landing page.
function Root() {
  const location = useLocation()
  const navigate = useNavigate()
  const inApp = isAppPath(location.pathname)
  const sitePage = pageOf(location.pathname)

  const [appOpened, setAppOpened] = useState(inApp)
  if (inApp && !appOpened) setAppOpened(true)

  // the site page shown: its code is loaded on the first visit, the other one when idle
  const [, setReady] = useState(0)
  useEffect(() => {
    if (!sitePage) return
    if (!loaded[sitePage]) void loadPage(sitePage).then(() => setReady((n) => n + 1))
    const other = sitePage === 'landing' ? 'report' : 'landing'
    const load = () => void loadPage(other).catch(() => {})
    if (typeof requestIdleCallback === 'function') {
      const id = requestIdleCallback(load, { timeout: 4000 })
      return () => cancelIdleCallback(id)
    }
    const id = setTimeout(load, 2000)
    return () => clearTimeout(id)
  }, [sitePage])

  // A switch between the two site pages: the old page stays until the new one has rendered, then
  // they crossfade (View Transitions; app/motion.css) while the top bar holds still.
  const path = useRef(location.pathname)
  const committed = useRef<(() => void) | null>(null)
  useLayoutEffect(() => {
    path.current = location.pathname
    committed.current?.()
    committed.current = null
  }, [location.pathname])

  // a photo dropped on the landing page, handed to Generate (in memory, nothing is uploaded)
  const [handedPhoto, setHandedPhoto] = useState<HandedPhoto | null>(null)
  const go = useCallback(
    async (to: string, file?: File) => {
      if (file) setHandedPhoto((p) => ({ file, id: (p?.id ?? 0) + 1 }))
      const target = pageOf(to)
      if (target) await loadPage(target).catch(() => {})
      const swap = target && pageOf(path.current) && to !== path.current && prefersMotion() && typeof document.startViewTransition === 'function'
      if (!swap) {
        navigate(to)
        window.scrollTo(0, 0)
        return
      }
      document.startViewTransition(
        () =>
          new Promise<void>((resolve) => {
            const done = () => {
              window.scrollTo(0, 0)
              resolve()
            }
            committed.current = done
            setTimeout(done, 1000) // never hold the old picture longer than this
            navigate(to)
          }),
      )
    },
    [navigate],
  )

  const toTop = useCallback(() => window.scrollTo({ top: 0, behavior: prefersMotion() ? 'smooth' : 'auto' }), [])

  // links from before the landing page: #/batch, #/review/:id, #batch ...
  const legacy = sitePage === 'landing' ? legacyHashPath(location.hash) : null
  if (legacy) return <Navigate to={legacy} replace />

  const Landing = loaded.landing
  const Report = loaded.report
  return (
    <>
      {sitePage && (
        <SiteHeader
          home={LANDING}
          onBrand={sitePage === 'landing' ? toTop : () => void go(LANDING)}
          report={{ href: REPORT, onGo: sitePage === 'report' ? toTop : () => void go(REPORT) }}
          app={{ href: APP, onGo: () => void go(APP) }}
          current={sitePage === 'report' ? 'report' : undefined}
          sections={sitePage === 'landing' ? LANDING_SECTIONS : undefined}
        />
      )}
      {sitePage === 'landing' && Landing && (
        <Landing paths={{ app: APP, batch: PATHS.batch, review: PATHS.review }} onGo={(to, file) => void go(to, file)} preloadApp={loadShell} />
      )}
      {sitePage === 'report' && Report && <Report />}
      {sitePage && (sitePage === 'landing' ? Landing : Report) && (
        <SiteFooter report={{ href: REPORT, onGo: sitePage === 'report' ? toTop : () => void go(REPORT) }} />
      )}
      {appOpened && (
        <div hidden={!inApp}>
          <Suspense fallback={null}>
            <Shell shown={inApp} handedPhoto={handedPhoto} />
          </Suspense>
        </div>
      )}
      {!inApp && !sitePage && <Navigate to={LANDING} replace />}
    </>
  )
}
