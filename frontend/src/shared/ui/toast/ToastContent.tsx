import i18n from '../../i18n/i18n'
import type { ToastContentProps } from 'react-toastify'
import { CloseIcon } from '../icons/icons'
import { Mascot } from '../mascot/Mascot'
import type { ToastInput, ToastTone } from './toasts'

// react-toastify calls this as a plain function (no hooks), so it reads i18n directly.
// The inside of one toast: the mascot (its mouth says how it went), title and body, the action, and the close button.
export function ToastContent({ closeToast, data }: ToastContentProps<ToastInput & { tone: ToastTone }>) {
  const { action } = data
  return (
    <div className="toast-content">
      <Mascot size={34} mood={data.tone} />
      <div className="toast-text">
        <p className="toast-title">{data.title}</p>
        {data.body && <p className="toast-body">{data.body}</p>}
      </div>
      {action && (
        <button
          type="button"
          className="toast-action"
          onClick={() => {
            action.run()
            closeToast()
          }}
        >
          {action.label}
        </button>
      )}
      <button type="button" className="toast-close" aria-label={i18n.t('toast.close', { title: data.title })} onClick={() => closeToast()}>
        <CloseIcon />
      </button>
    </div>
  )
}
