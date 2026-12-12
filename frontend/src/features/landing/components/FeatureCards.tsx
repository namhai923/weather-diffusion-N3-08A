import type { CSSProperties, ReactNode } from 'react'
import { useTranslation } from 'react-i18next'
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
  const { t } = useTranslation()
  return (
    <section className="lp-sec" id="how-it-works" aria-labelledby="lp-features-title">
      <div className="lp-sec-head">
        <h2 id="lp-features-title">{t('landing.features.title')}</h2>
        <p>{t('landing.features.lead')}</p>
      </div>
      <div className="lp-bento">
        <Tile
          size="wide"
          title={t('landing.features.pick.title')}
          height={330}
          collage={
            <>
              <Piece src={weatherCard} w={568} h={495} lift="a" alt={t('landing.features.pick.altWeatherCard')} at={{ l: 320, t: -30, w: 255, r: -2.5, ml: 12, mt: 0, mw: 200 }} />
              <Piece src={fineTune} w={580} h={489} lift="b" alt={t('landing.features.pick.altFineTune')} at={{ l: 505, t: 190, w: 255, r: 2, ml: 130, mt: 120, mw: 200 }} />
              <Sticker className="coin" at={{ l: 610, t: 36, w: 96, r: 12, ml: 230, mt: 10, mw: 72 }}>
                <WeatherIcon name="heavy-rain" />
              </Sticker>
            </>
          }
        >
          <p className="lp-copy">{t('landing.features.pick.copy')}</p>
        </Tile>

        <Tile
          size="narrow"
          title={t('landing.features.steps.title')}
          height={260}
          collage={
            <div className="lp-clip">
              <Piece src={stepRepainting} w={806} h={374} lift="b" alt={t('landing.features.steps.altRepainting')} at={{ l: 140, t: 120, w: 300, r: -4, ml: 60, mt: 10, mw: 290 }} />
              <Piece src={stepCheck} w={396} h={329} lift="a" alt={t('landing.features.steps.altCheck')} at={{ l: 190, t: 225, w: 175, r: 2.5, ml: 150, mt: 100, mw: 170 }} />
            </div>
          }
        >
          <p className="lp-copy narrow">{t('landing.features.steps.copy')}</p>
        </Tile>

        <Tile
          size="narrow"
          title={t('landing.features.labels.title')}
          height={190}
          collage={
            <>
              <Piece src={labelCheck} w={760} h={236} lift="a" alt={t('landing.features.labels.alt')} at={{ l: 28, t: 128, w: 330, r: -2, ml: 20, mt: 36, mw: 300 }} />
              <Sticker className="pill" at={{ l: 250, t: 92, r: 7, ml: 220, mt: 0 }}>
                {t('landing.features.labels.pill')} <span>9</span>
              </Sticker>
              <Sticker className="legend" at={{ l: 50, t: 236, r: 1.5, ml: 40, mt: 140 }}>
                <i className="you" />
                {t('landing.features.labels.legendYours')} <i className="kept" />
                {t('landing.features.labels.legendKept')} <i className="lost" />
                {t('landing.features.labels.legendLost')}
              </Sticker>
            </>
          }
        >
          <ul className="lp-checks">
            <li>{t('landing.features.labels.checkFile')}</li>
            <li>{t('landing.features.labels.checkHeld')}</li>
            <li>{t('landing.features.labels.checkAfter')}</li>
          </ul>
        </Tile>

        <Tile
          size="wide"
          title={t('landing.features.batch.title')}
          height={250}
          collage={
            <>
              <Piece src={batchProgress} w={1348} h={332} lift="a" alt={t('landing.features.batch.altProgress')} at={{ l: 330, t: 44, w: 390, r: -1.2, ml: 10, mt: 0, mw: 330 }} />
              <Piece src={reviewActions} w={990} h={96} lift="b" alt={t('landing.features.batch.altReview')} at={{ l: 345, t: 200, w: 370, r: 1.5, ml: 20, mt: 120, mw: 320 }} />
              <Sticker className="key orange" at={{ l: 742, t: 36, r: -10, ml: 270, mt: 170 }}>K</Sticker>
              <Sticker className="key" at={{ l: 748, t: 114, r: 6, ml: 200, mt: 180 }}>F</Sticker>
              <Sticker className="key cream" at={{ l: 736, t: 192, r: -4, ml: 130, mt: 176 }}>R</Sticker>
              <Sticker className="key peach" at={{ l: 750, t: 270, r: 9, ml: 60, mt: 182 }}>D</Sticker>
              <Sticker className="pass" at={{ l: 620, t: 284, r: -8, ml: 236, mt: 80 }}>✓ {t('landing.features.batch.pass')}</Sticker>
            </>
          }
        >
          <p className="lp-copy">{t('landing.features.batch.copy')}</p>
        </Tile>
      </div>
    </section>
  )
}
