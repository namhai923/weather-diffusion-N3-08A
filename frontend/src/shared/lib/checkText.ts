// The server's check, in plain words for the screen (exports keep the server's own words).

// "a photo of a street in heavy rain" -> "heavy rain"
export const targetName = (text: string) => text.replace(/^a photo of (a street (in |at |under |with )?)?/i, '')

// One of the check's reasons, as backend/verify/check.py writes them; an unknown one stays as it is.
export function plainReason(reason: string): string {
  const kept = reason.match(/^\d+ of (\d+) (.+) kept \(.*\); (\d+) lost$/)
  if (kept) return `${kept[3]} of ${kept[1]} ${kept[2].includes('label') ? 'labels' : 'objects'} lost`
  const only = reason.match(/^only (\d+) of (\d+) (.+) matched/)
  if (only) return `Only ${only[1]} of ${only[2]} ${only[3].includes('label') ? 'labels' : 'objects'} matched`
  const large = reason.match(/^large (.+) lost \(box \d+\)$/)
  if (large) return `A large ${large[1]} was lost`
  const look = reason.match(/^does not look like '(.+)' to CLIP/)
  if (look) return `Doesn't look like ${targetName(look[1])}`
  if (reason.startsWith('weather not checked')) return 'Weather not checked'
  if (/^no .+ to check$/.test(reason)) return 'Nothing to check'
  if (/^(none of the|the detector found none)/.test(reason)) return 'Nothing could be checked'
  return reason
}
