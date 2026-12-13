// The landing page's public API besides its lazily loaded page (page.ts): the sections the
// site's top bar links to, in page order, with the i18n keys of the link texts.
export const LANDING_SECTIONS = [
  { id: 'how-it-works', label: 'landing.nav.features' },
  { id: 'lp-weathers', label: 'landing.nav.weathers' },
  { id: 'lp-why', label: 'landing.nav.why' },
  { id: 'lp-flow', label: 'landing.nav.flow' },
  { id: 'lp-video', label: 'landing.nav.video' },
] as const
