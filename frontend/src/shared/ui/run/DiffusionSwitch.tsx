import { useId, useState } from 'react'
import { useTranslation } from 'react-i18next'
import { HoverTip, InfoIcon } from '../tip/HoverTip'

// The real-diffusion switch with its ⓘ: the run card of single and batch, Regenerate's menu.
export function DiffusionSwitch({ on, onChange }: { on: boolean; onChange: (on: boolean) => void }) {
  const { t } = useTranslation()
  const tipId = useId()
  // times it was flipped: the class alternates so the knob squashes again on each flip
  const [flips, setFlips] = useState(0)
  return (
    <div className="switch-row">
      <label className={`switch${flips ? ` squash-${flips % 2}` : ''}`}>
        <input
          type="checkbox"
          checked={on}
          onChange={(e) => {
            setFlips((n) => n + 1)
            onChange(e.target.checked)
          }}
        />
        <span className="switch-track" aria-hidden="true" />
        <b>{t('run.diffusion.label')}</b>
      </label>
      <HoverTip id={tipId} label={<InfoIcon label={t('run.diffusion.about')} />}>
        <dl>
          <dt>{t('run.diffusion.on')}</dt> <dd>{t('run.diffusion.onText')}</dd>
          <dt>{t('run.diffusion.off')}</dt> <dd>{t('run.diffusion.offText')}</dd>
        </dl>
      </HoverTip>
      <small className="credits-note">{t('run.diffusion.credits')}</small>
    </div>
  )
}
