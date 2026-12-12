import type { Verification } from '../api/client'
import i18n from '../i18n/i18n'
import { lostText } from './lostText'

// Why the check made its call, in a few words: "all 5 labels kept", "1 small car lost". Made from
// the check's numbers; its `reasons` (sentences for people) are only for the exports.
export function checkNote(v: Verification): string {
  const lost = v.objects.filter((o) => !o.kept)
  if (lost.length > 0) return lostText(lost)
  if (v.weather_ok === false) return i18n.t('common.check.weatherWeak')
  if (v.gt_boxes === 0) return i18n.t('common.check.nothingToCheck')
  if (v.baseline === 0) return i18n.t('common.check.nothingChecked')
  if (v.weather_ok === null) return i18n.t('common.check.weatherNotChecked')
  const what = v.label_source === 'labels' ? 'Labels' : 'Objects'
  if (v.kept < v.gt_boxes)
    return i18n.t(`common.check.${v.decision === 'pass' ? 'matched' : 'onlyMatched'}${what}`, { kept: v.kept, total: v.gt_boxes })
  return v.baseline === 1
    ? i18n.t(what === 'Labels' ? 'common.check.oneLabelKept' : 'common.check.oneObjectKept')
    : i18n.t(`common.check.all${what}Kept`, { total: v.baseline })
}
