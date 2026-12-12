// The site's routes, as data. The landing page is at /, the app under /app:
// /app, /app/batch, /app/batch/:key, /app/review, /app/review/:id. Vercel sends every path to
// index.html (vercel.json), and the old hash links (#/batch, #review, ...) are moved to /app
// on load (legacyHashPath).
export type View = 'single' | 'batch' | 'review'

export const LANDING = '/'
export const APP = '/app'
export const REPORT = '/report'

export const PATHS: Record<View, string> = { single: APP, batch: `${APP}/batch`, review: `${APP}/review` }

// the id names the view, a ":" part is an item in it; any other /app URL goes to single
export const ROUTES = [
  { id: 'single', path: APP },
  { id: 'batch', path: `${APP}/batch` },
  { id: 'batch:item', path: `${APP}/batch/:key` },
  { id: 'review', path: `${APP}/review` },
  { id: 'review:item', path: `${APP}/review/:id` },
]

export const viewOf = (routeId: string | undefined): View | null => {
  const v = routeId?.split(':')[0]
  return v === 'single' || v === 'batch' || v === 'review' ? v : null
}

export const isAppPath = (pathname: string) => pathname === APP || pathname.startsWith(`${APP}/`)

export const batchItemPath = (key: string) => `${PATHS.batch}/${encodeURIComponent(key)}`
export const reviewItemPath = (id: string) => `${PATHS.review}/${encodeURIComponent(id)}`

// The app used hash URLs before the landing page: #/, #/batch/:key, #/review/:id, and earlier
// #batch / #review. Returns where such a link lives now, or null for any other hash (the landing
// page's own #how-it-works anchors stay where they are).
export function legacyHashPath(hash: string): string | null {
  if (hash === '#batch' || hash === '#review') return `${APP}/${hash.slice(1)}`
  if (!hash.startsWith('#/')) return null
  const rest = hash.slice(2)
  return rest ? `${APP}/${rest}` : APP
}
