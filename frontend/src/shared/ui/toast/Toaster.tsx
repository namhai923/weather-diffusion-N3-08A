import { useSyncExternalStore } from 'react'
import { Slide, ToastContainer } from 'react-toastify'
import type { Toasts } from './toasts'
import './Toaster.css'

const PHONE = '(max-width: 760px)'
const subscribe = (change: () => void) => {
  const query = matchMedia(PHONE)
  query.addEventListener('change', change)
  return () => query.removeEventListener('change', change)
}
const isPhone = () => typeof matchMedia === 'function' && matchMedia(PHONE).matches

// The toasts, stacked bottom left on a computer (over the empty foot of the sidebar: top right
// would cover the Single/Batch switch, bottom right the Generate button), at the top on a phone.
// Each closes after its time (the line at its bottom shows what is left); pointing at it holds
// the time, and on a phone it can be swiped away.
export function Toaster({ toasts }: { toasts: Toasts }) {
  const phone = useSyncExternalStore(typeof matchMedia === 'function' ? subscribe : () => () => {}, isPhone)
  return (
    <ToastContainer
      containerId={toasts.containerId}
      position={phone ? 'top-center' : 'bottom-left'}
      aria-label="Notifications"
      transition={Slide}
      draggable="touch"
      closeOnClick={false}
      pauseOnFocusLoss={false}
    />
  )
}
