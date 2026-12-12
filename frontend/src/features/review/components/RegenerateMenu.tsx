import { useEffect, useEffectEvent, useState } from 'react'
import { useTranslation } from 'react-i18next'
import { formatDuration, type RunTiming } from '../../../shared/lib/runTiming'
import { useMenu } from '../../../shared/ui/menu/useMenu'
import '../../../shared/ui/menu/Menu.css'
import { DiffusionSwitch } from '../../../shared/ui/run/DiffusionSwitch'
import { useEstimate } from '../../../shared/ui/run/useRunTiming'
import { picksFor, suggestedPick, type Pick } from '../model/regenerate'
import type { ReviewItem } from '../model/review'

// Regenerate and its quick picks, with the one that answers the check marked, and whether to
// use diffusion (starts the way the image was made). R opens it; R again tries again.
export function RegenerateMenu({
  item,
  timing,
  disabled,
  active,
  onPick,
}: {
  item: ReviewItem
  timing: RunTiming
  disabled: boolean
  active: boolean
  onPick: (pick: Pick, useDiffusion: boolean) => void
}) {
  const { t } = useTranslation()
  const menu = useMenu()
  const [useDiffusion, setUseDiffusion] = useState(item.useDiffusion)
  const { seconds } = useEstimate(timing, useDiffusion ? 'diffusion' : 'preview')
  const suggested = suggestedPick(item)
  // the suggested one first: the menu opens on it
  const picks = picksFor(item.weather).sort((a, b) => Number(b === suggested?.pick) - Number(a === suggested?.pick))

  const pick = (p: Pick) => {
    menu.close()
    onPick(p, useDiffusion)
  }
  const onKeyDown = useEffectEvent((e: KeyboardEvent) => {
    const t = e.target as HTMLElement | null
    if (disabled || e.ctrlKey || e.metaKey || e.altKey || (t && /^(INPUT|SELECT|TEXTAREA)$/.test(t.tagName) && !menu.box.current?.contains(t))) return
    if (e.key.toLowerCase() !== 'r' || e.repeat) return
    if (menu.open) pick('again')
    else menu.toggle()
  })
  useEffect(() => {
    if (!active) return
    window.addEventListener('keydown', onKeyDown)
    return () => window.removeEventListener('keydown', onKeyDown)
  }, [active])

  return (
    <span className="menu-box regen-menu" ref={menu.box}>
      <button ref={menu.button} type="button" className="secondary" disabled={disabled} {...menu.buttonProps} onClick={menu.toggle}>
        {t('review.regen.button')} <kbd>R</kbd>
      </button>
      {menu.open && (
        <div className="menu" onKeyDown={menu.menuProps.onKeyDown}>
          <div id={menu.id} role="menu" aria-label={t('review.regen.button')} className="regen-picks">
            {picks.map((p) => {
              const why = suggested?.pick === p ? suggested.why : null
              return (
                <button key={p} type="button" role="menuitem" className={why ? 'suggested' : undefined} onClick={() => pick(p)}>
                  <span>
                    {t(`review.regen.picks.${p}.name`)}
                    <small>{why ? t('review.regen.suggested', { why }) : t(`review.regen.picks.${p}.note`)}</small>
                  </span>
                </button>
              )
            })}
          </div>
          <div className="regen-diffusion">
            <DiffusionSwitch on={useDiffusion} onChange={setUseDiffusion} />
            <small>≈ {formatDuration(seconds)}</small>
          </div>
        </div>
      )}
    </span>
  )
}
