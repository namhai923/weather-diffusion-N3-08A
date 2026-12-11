import { useId, useState } from 'react'
import { HoverTip, InfoIcon } from '../tip/HoverTip'

// The real-diffusion switch with its ⓘ: the run card of single and batch, Regenerate's menu.
export function DiffusionSwitch({ on, onChange }: { on: boolean; onChange: (on: boolean) => void }) {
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
        <b>Real diffusion</b>
      </label>
      <HoverTip id={tipId} label={<InfoIcon label="About real diffusion" />}>
        <dl>
          <dt>On</dt> <dd>AI redraws the photo (slower)</dd>
          <dt>Off</dt> <dd>Quick preview, effects only</dd>
        </dl>
      </HoverTip>
      <small className="credits-note">Uses Modal credits</small>
    </div>
  )
}
