// The site's two languages (English, Vietnamese) with i18next. Every user-facing string lives
// in en.json / vi.json; components read them with useTranslation, plain modules with i18n.t.
// The choice is remembered in localStorage; the first visit follows the browser's language.
import i18n from 'i18next'
import { initReactI18next } from 'react-i18next'
import en from './en.json'
import vi from './vi.json'

export const LANGUAGES = ['en', 'vi'] as const
export type Language = (typeof LANGUAGES)[number]
const KEY = 'weathergen.lang'

function firstLanguage(): Language {
  try {
    const saved = localStorage.getItem(KEY)
    if (saved === 'en' || saved === 'vi') return saved
  } catch {
    // storage blocked: fall back to the browser's language
  }
  return typeof navigator !== 'undefined' && navigator.language?.toLowerCase().startsWith('vi') ? 'vi' : 'en'
}

void i18n.use(initReactI18next).init({
  resources: { en: { translation: en }, vi: { translation: vi } },
  lng: firstLanguage(),
  fallbackLng: 'en',
  interpolation: { escapeValue: false }, // React escapes
  returnNull: false,
})

const setPageLanguage = (lng: string) => {
  if (typeof document !== 'undefined') document.documentElement.lang = lng
}
setPageLanguage(i18n.language)
i18n.on('languageChanged', setPageLanguage)

export function setLanguage(lng: Language) {
  void i18n.changeLanguage(lng)
  try {
    localStorage.setItem(KEY, lng)
  } catch {
    // not remembered, still switched
  }
}

export default i18n
