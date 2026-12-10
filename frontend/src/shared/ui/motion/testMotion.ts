// Tests only: make the browser say whether the person asked to reduce motion (jsdom has no
// matchMedia, so without this every moving extra stays off).
export function setReducedMotion(reduce: boolean | null): void {
  if (reduce === null) {
    Reflect.deleteProperty(window, 'matchMedia')
    return
  }
  Object.defineProperty(window, 'matchMedia', {
    configurable: true,
    writable: true,
    value: (query: string) => ({
      matches: reduce && query.includes('reduce'),
      media: query,
      addEventListener() {},
      removeEventListener() {},
    }),
  })
}
