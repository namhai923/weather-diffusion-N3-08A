import type { CSSProperties } from 'react'
import type { Job } from '../../api/client'

const jpeg = (b64: string) => `data:image/jpeg;base64,${b64}`

// H13, laid over a picture: the whole picture (`from`) zooms into the spot the details step
// changed most, as it was, then a line wipes it sharp. With `to` it ends by zooming back out to
// that whole picture. Nothing with reduced motion.
export function CloseupIn({ zoom, from, to }: { zoom: NonNullable<Job['artifacts']['details_zoom']>; from?: string; to?: string }) {
  const [x, y, w] = zoom.at
  return (
    <span className="closeup-in" aria-hidden="true" style={{ '--x': x, '--y': y, '--s': 1 / w } as CSSProperties}>
      {to && <img src={jpeg(zoom.after)} alt="" />}
      <img className="closeup-before" src={jpeg(zoom.before)} alt="" />
      <i />
      {from && <img className="closeup-whole" src={jpeg(from)} alt="" />}
      {to && <img className="closeup-out" src={jpeg(to)} alt="" />}
    </span>
  )
}
