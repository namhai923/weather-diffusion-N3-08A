import type { Verification } from '../api/client'
import { lostText } from './lostText'

// Why the check made its call, in a few words: "all 5 labels kept", "1 small car lost". Made from
// the check's numbers; its `reasons` (sentences for people) are only for the exports.
export function checkNote(v: Verification): string {
  const lost = v.objects.filter((o) => !o.kept)
  if (lost.length > 0) return lostText(lost)
  if (v.weather_ok === false) return 'weather too weak'
  if (v.gt_boxes === 0) return 'Nothing to check'
  if (v.baseline === 0) return 'Nothing could be checked'
  if (v.weather_ok === null) return 'Weather not checked'
  const what = v.label_source === 'labels' ? 'label' : 'object'
  if (v.kept < v.gt_boxes) return `${v.decision === 'pass' ? '' : 'Only '}${v.kept} of ${v.gt_boxes} ${what}s matched`
  return v.baseline === 1 ? `1 ${what} kept` : `all ${v.baseline} ${what}s kept`
}
