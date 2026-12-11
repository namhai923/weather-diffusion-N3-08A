import { useEffect, useEffectEvent, useRef, useState, type RefObject } from 'react'
import type { Box } from '../../api/client'

export const MIN_ZOOM = 1
export const MAX_ZOOM = 8
export const ZOOM_STEP = 1.5
export const BOX_ZOOM = 4

// x, y: where the zoomed layer's top-left corner sits in the viewport (px, <= 0);
// smooth: animate this change (buttons and keys), not wheel or drag
export type View = { s: number; x: number; y: number; smooth: boolean }

export const FIT: View = { s: 1, x: 0, y: 0, smooth: true }

const clamp = (v: number, lo: number, hi: number) => Math.max(lo, Math.min(hi, v))

// Keep the zoomed image covering the viewport: no empty edge can be dragged in.
export function clampView(v: View, w: number, h: number): View {
  const s = clamp(v.s, MIN_ZOOM, MAX_ZOOM)
  return {
    s,
    x: clamp(v.x, w - w * s, 0),
    y: clamp(v.y, h - h * s, 0),
    smooth: v.smooth,
  }
}

// Zoom by `factor`, keeping the point (cx, cy) of the viewport where it is.
export function zoomAt(v: View, factor: number, cx: number, cy: number, w: number, h: number, smooth = false): View {
  const s = clamp(v.s * factor, MIN_ZOOM, MAX_ZOOM)
  const k = s / v.s
  return clampView({ s, x: cx - (cx - v.x) * k, y: cy - (cy - v.y) * k, smooth }, w, h)
}

// Zoom so the box (image pixels) fills about 60% of the viewport, centred.
// The image is drawn with object-fit: contain, so it may have bars at the sides.
export function zoomToBox(box: Box, image: { w: number; h: number }, w: number, h: number): View {
  const k = Math.min(w / image.w, h / image.h)
  const ox = (w - image.w * k) / 2
  const oy = (h - image.h * k) / 2
  const bw = Math.max(1, (box[2] - box[0]) * k)
  const bh = Math.max(1, (box[3] - box[1]) * k)
  // at most 4x: a far car is a few pixels, more only shows blocks
  const s = clamp(Math.min(w / bw, h / bh) * 0.6, MIN_ZOOM, BOX_ZOOM)
  const cx = ox + ((box[0] + box[2]) / 2) * k
  const cy = oy + ((box[1] + box[3]) / 2) * k
  return clampView({ s, x: w / 2 - cx * s, y: h / 2 - cy * s, smooth: true }, w, h)
}

// Zoom and pan state of one viewport, or of two of the same size that show the same spot
// (`twin`: before and after). Wheel zooms around the pointer (the listener is not passive, so
// the page does not scroll under the image, except down when the image is not zoomed).
// Two fingers zoom and move it; `onPinch` is told when they start, to drop a drag begun by the first.
export function useZoom(viewport: RefObject<HTMLElement | null>, twin?: RefObject<HTMLElement | null>, onPinch?: () => void) {
  const [view, setView] = useState<View>(FIT)
  const viewRef = useRef(view)
  useEffect(() => {
    viewRef.current = view
  }, [view])

  // the viewport's place and size; with a point, of the viewport it is in
  const sizeOf = (at?: { clientX: number; clientY: number }) => {
    let r = viewport.current?.getBoundingClientRect()
    const t = at && twin?.current?.getBoundingClientRect()
    if (t && at.clientX >= t.left && at.clientX <= t.right && at.clientY >= t.top && at.clientY <= t.bottom) r = t
    return {
      w: r?.width || 1,
      h: r?.height || 1,
      left: r?.left ?? 0,
      top: r?.top ?? 0,
    }
  }

  useEffect(() => {
    const els = [viewport.current, twin?.current].filter((el) => el != null)
    const onWheel = (e: WheelEvent) => {
      if (viewRef.current.s <= MIN_ZOOM && e.deltaY > 0) return
      e.preventDefault()
      const el = e.currentTarget as HTMLElement
      const r = el.getBoundingClientRect()
      const [w, h] = [r.width || 1, r.height || 1]
      const dy = e.deltaMode === 1 ? e.deltaY * 16 : e.deltaMode === 2 ? e.deltaY * h : e.deltaY
      setView((v) => zoomAt(v, Math.exp(-dy * 0.0015), e.clientX - r.left, e.clientY - r.top, w, h))
    }
    els.forEach((el) => el.addEventListener('wheel', onWheel, { passive: false }))
    return () => els.forEach((el) => el.removeEventListener('wheel', onWheel))
  }, [viewport, twin])

  const pinchStarts = useEffectEvent(() => onPinch?.())
  useEffect(() => {
    const els = [viewport.current, twin?.current].filter((el) => el != null)
    const fingers = new Map<number, { x: number; y: number }>()
    const spread = () => {
      const [a, b] = [...fingers.values()]
      return { d: Math.hypot(a.x - b.x, a.y - b.y) || 1, x: (a.x + b.x) / 2, y: (a.y + b.y) / 2 }
    }
    const onDown = (e: PointerEvent) => {
      if (e.pointerType !== 'touch') return
      if (e.isPrimary) fingers.clear() // a first finger: nothing can be left over
      fingers.set(e.pointerId, { x: e.clientX, y: e.clientY })
      if (fingers.size < 2) return
      e.stopPropagation()
      if (fingers.size === 2) pinchStarts()
    }
    const onMove = (e: PointerEvent) => {
      if (!fingers.has(e.pointerId)) return
      const was = fingers.size === 2 ? spread() : null
      fingers.set(e.pointerId, { x: e.clientX, y: e.clientY })
      if (fingers.size > 1) e.stopPropagation()
      if (!was) return
      const now = spread()
      const r = (e.currentTarget as HTMLElement).getBoundingClientRect()
      const [w, h] = [r.width || 1, r.height || 1]
      setView((v) => {
        const z = zoomAt(v, now.d / was.d, was.x - r.left, was.y - r.top, w, h)
        return clampView({ ...z, x: z.x + now.x - was.x, y: z.y + now.y - was.y }, w, h)
      })
    }
    const onUp = (e: PointerEvent) => void fingers.delete(e.pointerId)
    // the page must not scroll under two fingers
    const onTouch = (e: TouchEvent) => e.touches.length > 1 && e.cancelable && e.preventDefault()
    for (const el of els) {
      el.addEventListener('pointerdown', onDown, true)
      el.addEventListener('pointermove', onMove, true)
      el.addEventListener('pointerup', onUp, true)
      el.addEventListener('pointercancel', onUp, true)
      el.addEventListener('touchstart', onTouch, { passive: false })
      el.addEventListener('touchmove', onTouch, { passive: false })
    }
    return () => {
      for (const el of els) {
        el.removeEventListener('pointerdown', onDown, true)
        el.removeEventListener('pointermove', onMove, true)
        el.removeEventListener('pointerup', onUp, true)
        el.removeEventListener('pointercancel', onUp, true)
        el.removeEventListener('touchstart', onTouch)
        el.removeEventListener('touchmove', onTouch)
      }
    }
  }, [viewport, twin])

  return {
    view,
    zoomed: view.s > 1.001,
    // zoom in or out around the viewport centre, or around a point (client px)
    zoomBy(factor: number, at?: { clientX: number; clientY: number }) {
      const { w, h, left, top } = sizeOf(at)
      const cx = at ? at.clientX - left : w / 2
      const cy = at ? at.clientY - top : h / 2
      setView((v) => zoomAt(v, factor, cx, cy, w, h, true))
    },
    // current pan, for a drag that moves from where it started
    position: () => ({ x: viewRef.current.x, y: viewRef.current.y }),
    panTo(x: number, y: number) {
      const { w, h } = sizeOf()
      setView((v) => clampView({ ...v, x, y, smooth: false }, w, h))
    },
    fit: () => setView(FIT),
    // back to fit at once (a new image), no animation
    reset: () => setView({ ...FIT, smooth: false }),
    focusBox(box: Box, image: { w: number; h: number }) {
      const { w, h } = sizeOf()
      setView(zoomToBox(box, image, w, h))
    },
  }
}

export type Zoom = ReturnType<typeof useZoom>
