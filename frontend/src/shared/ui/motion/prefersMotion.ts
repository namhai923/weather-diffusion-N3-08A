// True when moving extras may run: the browser can say (jsdom cannot, so tests get none) and
// the person has not asked their system to reduce motion.
export function prefersMotion(): boolean {
  return typeof window !== 'undefined' && typeof window.matchMedia === 'function'
    ? !window.matchMedia('(prefers-reduced-motion: reduce)').matches
    : false
}
