// The folder rules, checked on every test run (see docs/DEVELOPMENT.md, "Frontend layout"):
// app/ may import features/ and shared/; a feature may import shared/ but never another feature
// or app/; shared/ imports neither. From outside a feature only its public entry points are
// imported (index.ts, and page.ts for a lazily loaded page). No index.ts barrels anywhere else.
// shared/lib stays free of React and of shared/ui.
import { describe, expect, it } from 'vitest'

// Every source file's text, read by Vite (no Node APIs, so the app's tsconfig types it).
const SOURCES = import.meta.glob<string>(['./**/*.ts', './**/*.tsx'], { query: '?raw', import: 'default', eager: true })
const TOP = new Set(['app', 'features', 'shared'])

const text = (f: string) => SOURCES[`./${f}`]
const files = Object.keys(SOURCES).map((k) => k.slice(2))
const IMPORT = /(?:from\s+|import\s*\(\s*|import\s+)'(\.[^']*)'/g

// "features/batch/components" + "../../../shared/api/run" -> "shared/api/run"
function join(dir: string, spec: string): string {
  const parts = dir ? dir.split('/') : []
  for (const s of spec.split('/')) {
    if (s === '..') parts.pop()
    else if (s !== '.') parts.push(s)
  }
  return parts.join('/')
}
const dirOf = (f: string) => f.split('/').slice(0, -1).join('/')

type Edge = { from: string; to: string }
const edges: Edge[] = files.flatMap((f) => {
  return [...text(f).matchAll(IMPORT)].map((m) => ({ from: f, to: join(dirOf(f), m[1]) }))
})

const area = (p: string) => p.split('/')[0]
const feature = (p: string) => (area(p) === 'features' ? p.split('/')[1] : null)
const isTest = (f: string) => /\.test\.tsx?$/.test(f)
const show = (es: Edge[]) => es.map((e) => `${e.from} -> ${e.to}`)

describe('frontend layout', () => {
  it('keeps source files in app/, features/ or shared/', () => {
    expect(edges.length).toBeGreaterThan(50) // the import scan found the imports
    const loose = files.filter((f) => f.includes('/') && !TOP.has(area(f)))
    const rootFiles = files.filter((f) => !f.includes('/'))
    expect(loose).toEqual([])
    expect(rootFiles.sort()).toEqual(['main.tsx', 'test-setup.ts', 'vite-env.d.ts']) // this file does not list itself
  })

  it('shared/ imports nothing from features/ or app/', () => {
    expect(show(edges.filter((e) => area(e.from) === 'shared' && area(e.to) !== 'shared'))).toEqual([])
  })

  it('a feature imports neither another feature nor app/', () => {
    const bad = edges.filter(
      (e) => feature(e.from) && (area(e.to) === 'app' || (feature(e.to) && feature(e.to) !== feature(e.from))),
    )
    expect(show(bad)).toEqual([])
  })

  it('app/ reaches a feature only through its index.ts or page.ts', () => {
    const bad = edges.filter(
      (e) =>
        area(e.from) === 'app' &&
        !isTest(e.from) &&
        feature(e.to) &&
        !/^features\/[^/]+(\/(index|page))?(\.tsx?)?$/.test(e.to),
    )
    expect(show(bad)).toEqual([])
  })

  it('has no index.ts barrels outside the feature roots', () => {
    const barrels = files.filter((f) => /(^|\/)index\.tsx?$/.test(f) && !/^features\/[^/]+\/index\.ts$/.test(f))
    expect(barrels).toEqual([])
  })

  it('shared/lib imports nothing from shared/ui', () => {
    expect(show(edges.filter((e) => e.from.startsWith('shared/lib/') && e.to.startsWith('shared/ui/')))).toEqual([])
  })

  it('keeps shared/lib free of React', () => {
    const withReact = files.filter((f) => f.startsWith('shared/lib/') && /from 'react'/.test(text(f)))
    expect(withReact).toEqual([])
  })
})
