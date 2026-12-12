import { useState, type CSSProperties } from 'react'
import { useTranslation } from 'react-i18next'
import { LANGUAGES, setLanguage, type Language } from '../../i18n/i18n'
import { prefersMotion } from '../motion/prefersMotion'
import './LanguageSwitch.css'

// The page's words fade back in after a switch, so the change reads as one move, not a jump
function fadePageIn() {
  if (!prefersMotion()) return
  const root = document.documentElement
  root.classList.remove('lang-swap')
  void root.offsetWidth // restart the fade on a quick second switch
  root.classList.add('lang-swap')
}

// EN / VI: a dark thumb slides to the chosen language, squashing as it lands like the app's
// switch knob. The choice is remembered.
export function LanguageSwitch({ className }: { className?: string }) {
  const { t, i18n } = useTranslation()
  const current = (i18n.resolvedLanguage ?? 'en') as Language
  // times it moved: the class alternates so the thumb squashes again on each move
  const [moves, setMoves] = useState(0)
  return (
    <div
      className={['lang-switch', className].filter(Boolean).join(' ')}
      role="group"
      aria-label={t('language.label')}
      style={{ '--at': Math.max(0, LANGUAGES.indexOf(current)) } as CSSProperties}
    >
      <span className={`lang-thumb${moves ? ` squash-${moves % 2}` : ''}`} aria-hidden="true" />
      {LANGUAGES.map((lng) => (
        <button
          key={lng}
          type="button"
          lang={lng}
          aria-pressed={current === lng}
          aria-label={t(`language.${lng}`)}
          onClick={() => {
            if (lng === current) return
            setMoves((n) => n + 1)
            fadePageIn()
            setLanguage(lng)
          }}
        >
          {lng.toUpperCase()}
        </button>
      ))}
    </div>
  )
}
