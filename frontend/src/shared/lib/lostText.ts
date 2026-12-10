import type { Verification } from '../api/client'

// "1 small car lost", "2 large cars lost": the lost objects by size and category
export function lostText(lost: Verification['objects']): string {
  const counts = new Map<string, number>()
  for (const o of lost) counts.set(`${o.size} ${o.category}`, (counts.get(`${o.size} ${o.category}`) ?? 0) + 1)
  return [...counts].map(([what, n]) => `${n} ${what}${n > 1 ? 's' : ''}`).join(', ') + ' lost'
}
