import { useTranslation } from 'react-i18next'
import { LANGUAGES, setLanguage, type Language } from '../../i18n/i18n'
import './LanguageSwitch.css'

// EN / VI: two small buttons, the chosen one pressed. The choice is remembered.
export function LanguageSwitch({ className }: { className?: string }) {
  const { t, i18n } = useTranslation()
  const current = (i18n.resolvedLanguage ?? 'en') as Language
  return (
    <div className={['lang-switch', className].filter(Boolean).join(' ')} role="group" aria-label={t('language.label')}>
      {LANGUAGES.map((lng) => (
        <button key={lng} type="button" lang={lng} aria-pressed={current === lng} aria-label={t(`language.${lng}`)} onClick={() => setLanguage(lng)}>
          {lng.toUpperCase()}
        </button>
      ))}
    </div>
  )
}
