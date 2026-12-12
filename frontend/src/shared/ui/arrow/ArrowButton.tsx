import { useTranslation } from 'react-i18next'
import './arrow.css'

// The square ‹ › button: previous / next image, in review and the batch image dialog.
export function ArrowButton({ to, onClick }: { to: 'previous' | 'next'; onClick: () => void }) {
  const { t } = useTranslation()
  const back = to === 'previous'
  return (
    <button
      type="button"
      className="arrow-button"
      aria-label={back ? t('common.arrow.previous') : t('common.arrow.next')}
      title={back ? t('common.arrow.previousTitle') : t('common.arrow.nextTitle')}
      onClick={onClick}
    >
      <svg width={18} height={18} viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth={2.2} strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
        <path d={back ? 'M15 5l-7 7 7 7' : 'M9 5l7 7-7 7'} />
      </svg>
    </button>
  )
}
