import { useEffect, useRef, useState, type CSSProperties, type KeyboardEvent, type PointerEvent } from 'react'
import { Trans, useTranslation } from 'react-i18next'
import { WeatherIcon } from '../../../shared/ui/icons/icons'
import { isImage, useFileDrop } from '../../../shared/ui/fileDrop/useFileDrop'
import { prefersMotion } from '../../../shared/ui/motion/prefersMotion'
import type { WeatherIconName } from '../../../shared/lib/presets'
import '../../../shared/ui/weather/WeatherSettings.css'
import { LABEL_BOXES, MOVER_BOX, MOVER_CSS, MOVERS, place, type SceneWeather } from './street'
import { StreetScene } from './StreetScene'
import { useMoverDelays } from './useMoverDelays'
import { PageLink } from '../../../shared/ui/pageLink/PageLink'

// chip and tag: the chip's name and the picture's tag, as i18n keys (translated at render)
const LOOKS: { id: Exclude<SceneWeather, 'clear'>; chip: string; tag: string; icon: WeatherIconName }[] = [
  { id: 'rain', chip: 'landing.hero.looks.rain.chip', tag: 'landing.hero.looks.rain.tag', icon: 'heavy-rain' },
  { id: 'fog', chip: 'landing.hero.looks.fog.chip', tag: 'landing.hero.looks.fog.tag', icon: 'fog' },
  { id: 'snow', chip: 'landing.hero.looks.snow.chip', tag: 'landing.hero.looks.snow.tag', icon: 'snow' },
  { id: 'night', chip: 'landing.hero.looks.night.chip', tag: 'landing.hero.looks.night.tag', icon: 'night' },
]

// weather "coins" floating round the headline (computer only)
// depth: how far a coin drifts with the pointer (bigger = nearer); negative ones drift the other way
const COINS: { icon: WeatherIconName; depth: number; style: CSSProperties }[] = [
  { icon: 'clear', depth: 1.4, style: { left: 60, top: 60, width: 130, height: 130, background: 'var(--yellow)', rotate: '-12deg' } },
  { icon: 'heavy-rain', depth: 2.2, style: { left: -40, top: 300, width: 190, height: 190, background: '#fff', rotate: '8deg', animationDelay: '-2s' } },
  { icon: 'snow', depth: -1.2, style: { right: 70, top: 40, width: 120, height: 120, background: 'var(--peach)', rotate: '14deg', animationDelay: '-4s' } },
  { icon: 'night', depth: -1.9, style: { right: -30, top: 250, width: 170, height: 170, background: '#fff', rotate: '-10deg', animationDelay: '-1s' } },
  { icon: 'fog', depth: 0.8, style: { left: 200, top: 210, width: 84, height: 84, background: 'var(--cream)', rotate: '20deg', animationDelay: '-3s' } },
]

// the app's weather chip (WeatherSettings.css): dashed until picked, acts its weather out on
// hover, ripples and throws one orange ring when pressed
function WeatherChip({ on, icon, label, onPick }: { on: boolean; icon: WeatherIconName; label: string; onPick: () => void }) {
  const [burst, setBurst] = useState(0)
  return (
    <button
      type="button"
      className="chip lp-hero-chip"
      aria-pressed={on}
      onClick={() => {
        setBurst((n) => n + 1)
        onPick()
      }}
    >
      <WeatherIcon name={icon} size={26} />
      {label}
      {burst > 0 && <span key={burst} className="chip-burst" aria-hidden="true" onAnimationEnd={() => setBurst(0)} />}
    </button>
  )
}

// The coins follow the pointer like Gumroad's: each drifts and turns a little by its depth,
// eased so it trails the mouse. Computer mouse only, and not with reduced motion.
function useCoinDrift() {
  const ref = useRef<HTMLElement>(null)
  useEffect(() => {
    const hero = ref.current
    if (!hero || !prefersMotion() || !matchMedia('(hover: hover) and (pointer: fine)').matches) return
    const goal = { x: 0, y: 0 }
    const now = { x: 0, y: 0 }
    let frame = 0
    const step = () => {
      now.x += (goal.x - now.x) * 0.08
      now.y += (goal.y - now.y) * 0.08
      hero.style.setProperty('--px', now.x.toFixed(3))
      hero.style.setProperty('--py', now.y.toFixed(3))
      frame = Math.abs(goal.x - now.x) + Math.abs(goal.y - now.y) > 0.002 ? requestAnimationFrame(step) : 0
    }
    const onMove = (e: globalThis.PointerEvent) => {
      if (e.pointerType !== 'mouse') return
      const r = hero.getBoundingClientRect()
      if (r.bottom < 0 || r.top > innerHeight) return // scrolled away
      goal.x = Math.max(-1, Math.min(1, (e.clientX - (r.left + r.width / 2)) / (r.width / 2)))
      goal.y = Math.max(-1, Math.min(1, (e.clientY - (r.top + r.height / 2)) / (r.height / 2)))
      if (!frame) frame = requestAnimationFrame(step)
    }
    window.addEventListener('pointermove', onMove)
    return () => {
      window.removeEventListener('pointermove', onMove)
      cancelAnimationFrame(frame)
    }
  }, [])
  return ref
}

// The label boxes over both pictures: the bikes' boxes ride with the bikes, on the same clock
function LabelBoxes() {
  const delays = useMoverDelays()
  return (
    <svg className="lp-boxes" viewBox="0 0 1280 720" preserveAspectRatio="xMidYMid slice" aria-hidden="true">
      {LABEL_BOXES.map((b) => (
        <rect key={b.name} x={b.x} y={b.y} width={b.w} height={b.h} rx={3} />
      ))}
      {MOVERS.map((m) => (
        <g key={m.id} className={m.id} transform={place(m.x, m.rest)} style={{ animationDelay: delays[m.id] }}>
          <rect x={MOVER_BOX.x} y={MOVER_BOX.y} width={MOVER_BOX.w} height={MOVER_BOX.h} rx={0.02} />
        </g>
      ))}
    </svg>
  )
}

export function Hero({ appPath, onTry }: { appPath: string; onTry: (file?: File) => void }) {
  const { t } = useTranslation()
  const [look, setLook] = useState(LOOKS[0])
  const [split, setSplit] = useState(44) // % of the picture still clear, from the left
  const frameRef = useRef<HTMLDivElement>(null)
  const take = (files: File[] | FileList | null) => {
    const photo = Array.from(files ?? []).find(isImage)
    if (photo) onTry(photo)
  }
  const { dragging, dropProps } = useFileDrop(take)
  const heroRef = useCoinDrift()

  const follow = (e: PointerEvent) => {
    const r = frameRef.current?.getBoundingClientRect()
    if (r && r.width > 0) setSplit(Math.round(Math.max(0, Math.min(100, ((e.clientX - r.left) / r.width) * 100))))
  }
  const keys = (e: KeyboardEvent) => {
    const step = { ArrowLeft: -5, ArrowDown: -5, ArrowRight: 5, ArrowUp: 5 }[e.key]
    if (step) setSplit((s) => Math.max(0, Math.min(100, s + step)))
    else if (e.key === 'Home') setSplit(0)
    else if (e.key === 'End') setSplit(100)
    else return
    e.preventDefault()
  }

  return (
    <>
      <section className="lp-hero" ref={heroRef}>
        <div className="lp-coins" aria-hidden="true">
          {COINS.map((c) => (
            <span key={c.icon} className="lp-coin" style={{ ...c.style, '--depth': c.depth } as CSSProperties}>
              <WeatherIcon name={c.icon} />
            </span>
          ))}
        </div>
        <h1>
          <Trans i18nKey="landing.hero.title" components={{ br: <br />, em: <em /> }} />
        </h1>
        <p>{t('landing.hero.lead')}</p>
        <div className="lp-hero-row">
          <PageLink className="primary lp-btn" href={appPath} onGo={() => onTry()}>
            {t('landing.hero.open')}
          </PageLink>
          <label className={`lp-drop${dragging ? ' over' : ''}`} {...dropProps}>
            <span>{dragging ? t('landing.hero.dropOver') : t('landing.hero.drop')}</span>
            <i aria-hidden="true">↑</i>
            <input
              className="visually-hidden"
              type="file"
              accept="image/*"
              onChange={(e) => {
                take(e.currentTarget.files)
                e.currentTarget.value = ''
              }}
            />
          </label>
        </div>
        <small>{t('landing.hero.note')}</small>
      </section>

      <div className="lp-hero-card">
        <div
          ref={frameRef}
          className="lp-wipe"
          role="slider"
          tabIndex={0}
          aria-label={t('landing.hero.compare', { weather: t(look.tag).toLowerCase() })}
          aria-valuemin={0}
          aria-valuemax={100}
          aria-valuenow={split}
          aria-valuetext={t('landing.hero.compareValue', { split })}
          style={{ '--x': `${split}%` } as CSSProperties}
          onPointerDown={(e) => {
            e.currentTarget.setPointerCapture(e.pointerId)
            follow(e)
          }}
          onPointerMove={(e) => {
            if (e.buttons) follow(e)
          }}
          onKeyDown={keys}
        >
          <StreetScene weather="clear" />
          <div className="lp-after">
            <StreetScene weather={look.id} />
          </div>
          <LabelBoxes />
          <span className="lp-tag" style={{ left: 14, top: 14 }}>
            {t('landing.hero.yourPhoto')}
          </span>
          <span className="lp-tag" style={{ right: 14, top: 14 }}>
            {t(look.tag)}
          </span>
          <span className="lp-handle" aria-hidden="true" />
        </div>
        <style>{MOVER_CSS}</style>
        <div className="lp-chips" role="group" aria-label={t('landing.hero.weather')}>
          {LOOKS.map((l) => (
            <WeatherChip key={l.id} on={l.id === look.id} icon={l.icon} label={t(l.chip)} onPick={() => setLook(l)} />
          ))}
        </div>
      </div>
    </>
  )
}
