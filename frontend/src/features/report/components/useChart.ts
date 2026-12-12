import { useCallback, useLayoutEffect, useRef, useState, type MouseEvent, type ReactNode } from 'react'

// Width of an element, following resizes, so a chart draws at its real width (min 280).
export function useWidth<T extends HTMLElement>() {
  const ref = useRef<T>(null)
  const [width, setWidth] = useState(0)
  useLayoutEffect(() => {
    const el = ref.current
    if (!el) return
    setWidth(el.clientWidth)
    if (typeof ResizeObserver !== 'function') return
    const ro = new ResizeObserver(() => setWidth(el.clientWidth))
    ro.observe(el)
    return () => ro.disconnect()
  }, [])
  return [ref, Math.max(280, width)] as const
}

export type TipState = { x: number; y: number; body: ReactNode } | null

// A tooltip that follows the pointer and stays inside the window.
export function useTip() {
  const [tip, setTip] = useState<TipState>(null)
  const show = useCallback((e: MouseEvent, body: ReactNode) => setTip({ x: e.clientX, y: e.clientY, body }), [])
  const hide = useCallback(() => setTip(null), [])
  return { tip, show, hide }
}
