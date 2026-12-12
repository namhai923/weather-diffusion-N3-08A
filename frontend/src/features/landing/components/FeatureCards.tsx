import type { CSSProperties, ReactNode } from 'react'
import { WeatherIcon } from '../../../shared/ui/icons/icons'
import weatherCard from '../assets/weather-card.png'
import fineTune from '../assets/fine-tune.png'
import stepRepainting from '../assets/step-repainting.png'
import stepCheck from '../assets/step-check.png'
import labelCheck from '../assets/label-check.png'
import batchProgress from '../assets/batch-progress.png'
import reviewActions from '../assets/review-actions.png'

// "Everything a weather run needs": four cards, each a collage of the app's own screens
// (pictures of its cards, taken at 2x) with stickers, as Gumroad shows its product. The pieces
// spill past the card's edge on a computer; on a phone they sit in a box above the text.

// where a piece or sticker sits: left, top, width (px) and turn on a computer; m* on a phone
type At = { l: number; t: number; w?: number; r?: number; ml: number; mt: number; mw?: number }
const place = (a: At) =>
  ({
    '--l': `${a.l}px`,
    '--t': `${a.t}px`,
    '--w': a.w ? `${a.w}px` : 'auto',
    '--r': `${a.r ?? 0}deg`,
    '--ml': `${a.ml}px`,
    '--mt': `${a.mt}px`,
    '--mw': a.mw ? `${a.mw}px` : a.w ? `${a.w}px` : 'auto',
  }) as CSSProperties

function Piece({ src, w, h, alt, at, lift }: { src: string; w: number; h: number; alt: string; at: At; lift: 'a' | 'b' }) {
  return (
    <div className={`lp-ui ${lift}`} style={place(at)}>
      <img src={src} width={w} height={h} alt={alt} loading="lazy" decoding="async" />
    </div>
  )
}

function Sticker({ className, at, children, style }: { className: string; at: At; children: ReactNode; style?: CSSProperties }) {
  return (
    <div className={`lp-stk ${className}`} style={{ ...place(at), ...style }} aria-hidden="true">
      {children}
    </div>
  )
}

function Tile({ size, title, collage, height, children }: { size: 'wide' | 'narrow'; title: string; collage: ReactNode; height: number; children: ReactNode }) {
  return (
    <article className={`lp-tile ${size}`}>
      <h3>{title}</h3>
      <div className="lp-collage" style={{ '--mh': `${height}px` } as CSSProperties}>
        {collage}
      </div>
      {children}
    </article>
  )
}

export function FeatureCards() {
  return (
    <section className="lp-sec" id="how-it-works" aria-labelledby="lp-features-title">
      <div className="lp-sec-head">
        <h2 id="lp-features-title">Everything a weather run needs</h2>
        <p>Pick a weather, watch it work, check it, keep it.</p>
      </div>
      <div className="lp-bento">
        <Tile
          size="wide"
          title="Pick the weather"
          height={330}
          collage={
            <>
              <Piece src={weatherCard} w={568} h={495} lift="a" alt="Weather card: weather and time of day chips" at={{ l: 320, t: -30, w: 255, r: -2.5, ml: 12, mt: 0, mw: 200 }} />
              <Piece src={fineTune} w={580} h={489} lift="b" alt="Fine-tune sliders: cloudiness, precipitation, fog, wetness, snow" at={{ l: 505, t: 190, w: 255, r: 2, ml: 130, mt: 120, mw: 200 }} />
              <Sticker className="coin" at={{ l: 610, t: 36, w: 96, r: 12, ml: 230, mt: 10, mw: 72 }}>
                <WeatherIcon name="heavy-rain" />
              </Sticker>
            </>
          }
        >
          <p className="lp-copy">Rain, fog, snow, golden hour, dusk or night. Start from a preset, then fine-tune each slider.</p>
        </Tile>

        <Tile
          size="narrow"
          title="Watch every step"
          height={260}
          collage={
            <div className="lp-clip">
              <Piece src={stepRepainting} w={806} h={374} lift="b" alt="Step card: Repainting, 30 steps, 9 label boxes held still" at={{ l: 140, t: 120, w: 300, r: -4, ml: 60, mt: 10, mw: 290 }} />
              <Piece src={stepCheck} w={396} h={329} lift="a" alt="Step card: Label check, 5 of 5 objects found again, Pass" at={{ l: 190, t: 225, w: 175, r: 2.5, ml: 150, mt: 100, mw: 170 }} />
            </div>
          }
        >
          <p className="lp-copy narrow">Distance, outlines, repainting, weather, details. You see each one.</p>
        </Tile>

        <Tile
          size="narrow"
          title="Made for labels"
          height={190}
          collage={
            <>
              <Piece src={labelCheck} w={760} h={236} lift="a" alt="Label check: 5 of 5, Pass, all labels still fit" at={{ l: 28, t: 128, w: 330, r: -2, ml: 20, mt: 36, mw: 300 }} />
              <Sticker className="pill" at={{ l: 250, t: 92, r: 7, ml: 220, mt: 0 }}>
                Labels <span>9</span>
              </Sticker>
              <Sticker className="legend" at={{ l: 50, t: 236, r: 1.5, ml: 40, mt: 140 }}>
                <i className="you" />
                your labels <i className="kept" />
                kept <i className="lost" />
                lost
              </Sticker>
            </>
          }
        >
          <ul className="lp-checks">
            <li>Bring a labels file, or paste boxes.</li>
            <li>Boxes are held while it repaints.</li>
            <li>Every label is checked after.</li>
          </ul>
        </Tile>

        <Tile
          size="wide"
          title="Batch it, check it, keep it"
          height={250}
          collage={
            <>
              <Piece src={batchProgress} w={1348} h={332} lift="a" alt="Batch progress: all 7 done, 3 pass, 3 review, 1 reject, 90% of labels kept" at={{ l: 330, t: 44, w: 390, r: -1.2, ml: 10, mt: 0, mw: 330 }} />
              <Piece src={reviewActions} w={990} h={96} lift="b" alt="Review buttons: Keep as is, Keep my fixes, Regenerate, Dump" at={{ l: 345, t: 200, w: 370, r: 1.5, ml: 20, mt: 120, mw: 320 }} />
              <Sticker className="key orange" at={{ l: 742, t: 36, r: -10, ml: 270, mt: 170 }}>K</Sticker>
              <Sticker className="key" at={{ l: 748, t: 114, r: 6, ml: 200, mt: 180 }}>F</Sticker>
              <Sticker className="key cream" at={{ l: 736, t: 192, r: -4, ml: 130, mt: 176 }}>R</Sticker>
              <Sticker className="key peach" at={{ l: 750, t: 270, r: 9, ml: 60, mt: 182 }}>D</Sticker>
              <Sticker className="pass" at={{ l: 620, t: 284, r: -8, ml: 236, mt: 80 }}>✓ Pass</Sticker>
            </>
          }
        >
          <p className="lp-copy">Up to 200 photos at once. Each image gets a label check; you keep it, fix it, redo it or drop it.</p>
        </Tile>
      </div>
    </section>
  )
}
