import type { Verification } from '../api/client'
import i18n from '../i18n/i18n'

// "1 small car lost", "2 large cars lost": the lost objects by size and category (the category is
// the BDD class name, kept as it is)
export function lostText(lost: Verification['objects']): string {
  const counts = new Map<string, { size: string; category: string; n: number }>()
  for (const o of lost) {
    const key = `${o.size} ${o.category}`
    const c = counts.get(key) ?? { size: o.size, category: o.category, n: 0 }
    counts.set(key, { ...c, n: c.n + 1 })
  }
  const items = [...counts.values()]
    .map(({ size, category, n }) =>
      i18n.t('common.check.lostItem', { count: n, size: i18n.t(`common.size.${size}`, { defaultValue: size }), category }),
    )
    .join(', ')
  return i18n.t('common.check.lost', { items })
}
