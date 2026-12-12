import type { JobStep } from '../../api/client'
import i18n from '../../i18n/i18n'

// A step's name: the server sends it in English (backend app/jobs.py STEPS). English shows the
// server's own label; other languages name the step by its id.
export const stepLabel = (step: Pick<JobStep, 'id' | 'label'>): string =>
  i18n.t(`steps.name.${step.id}`, { label: step.label, defaultValue: step.label })
