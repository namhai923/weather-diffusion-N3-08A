import { useTranslation } from 'react-i18next'
import { Slide, ToastContainer } from 'react-toastify'
import { useMedia } from '../media/useMedia'
import type { Toasts } from './toasts'
import './Toaster.css'

const PHONE = '(max-width: 760px)'
// The toasts, stacked bottom left on a computer (over the empty foot of the sidebar: top right
// would cover the Single/Batch switch, bottom right the Generate button), at the top on a phone.
// Each closes after its time (the line at its bottom shows what is left); pointing at it holds
// the time, and on a phone it can be swiped away.
export function Toaster({ toasts }: { toasts: Toasts }) {
  const { t } = useTranslation()
  const phone = useMedia(PHONE)
  return (
    <ToastContainer
      containerId={toasts.containerId}
      position={phone ? 'top-center' : 'bottom-left'}
      aria-label={t('toast.region')}
      transition={Slide}
      draggable="touch"
      closeOnClick={false}
      pauseOnFocusLoss={false}
    />
  )
}
