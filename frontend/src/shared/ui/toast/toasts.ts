// Toasts: short notes about something that just happened, shown in a corner for a few seconds.
// One store per app (made by the shell, passed as `toasts`), drawn by the Toaster; built on
// react-toastify, which stacks them, holds the time while pointed at and slides the others
// into place when one leaves. Use a toast for news the person may not be looking at (a run that
// ended on another tab) or for a step they may want to undo; keep errors about a field next to it.
import { toast, type Id } from 'react-toastify'
import { ToastContent } from './ToastContent'

export type ToastTone = 'done' | 'info' | 'warn' | 'error'

// one button; the toast closes after it runs
export type ToastAction = { label: string; run: () => void }

export type ToastInput = {
  tone?: ToastTone // default 'done'
  title: string
  body?: string
  action?: ToastAction
  // ms on screen; null = until closed. Default: errors stay, the rest 5 s (8 s with an action)
  duration?: number | null
}

export type Toasts = ReturnType<typeof createToasts>

export function defaultDuration(tone: ToastTone, hasAction: boolean): number | null {
  if (tone === 'error') return null
  return hasAction ? 8000 : 5000
}

let containers = 0

export function createToasts() {
  // each app draws its own toasts only (tests render many apps)
  const containerId = `toasts-${++containers}`
  return {
    containerId,
    // shows a toast and returns its id; toasts stack, newest nearest the corner
    show(input: ToastInput): Id {
      const tone = input.tone ?? 'done'
      const duration = input.duration === undefined ? defaultDuration(tone, !!input.action) : input.duration
      return toast(ToastContent, {
        containerId,
        data: { ...input, tone },
        autoClose: duration ?? false,
        // errors are announced at once, the rest politely
        role: tone === 'error' ? 'alert' : 'status',
        className: `toast tone-${tone}`,
        progressClassName: 'toast-time',
        icon: false,
        closeButton: false,
      })
    },
    dismiss(id: Id) {
      toast.dismiss({ id, containerId })
    },
  }
}
