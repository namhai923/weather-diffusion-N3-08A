import type { Verification } from '../api/client'
import { plainReason } from './checkText'
import { lostText } from './lostText'

// Why the check made its call, in a few words: "all 5 labels kept", "1 small car lost".
export function checkNote(v: Verification): string {
  const lost = v.objects.filter((o) => !o.kept)
  if (lost.length > 0) return lostText(lost)
  if (v.weather_ok === false) return 'weather too weak'
  if (v.decision !== 'pass' && v.reasons.length > 0) return plainReason(v.reasons[0])
  if (v.baseline === 0) return 'nothing to compare'
  const what = v.label_source === 'labels' ? 'label' : 'object'
  if (v.kept < v.gt_boxes) return `${v.kept} of ${v.gt_boxes} ${what}s matched`
  return v.baseline === 1 ? `1 ${what} kept` : `all ${v.baseline} ${what}s kept`
}
