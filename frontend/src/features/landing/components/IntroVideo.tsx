import { Trans, useTranslation } from 'react-i18next'
import { Mascot } from '../../../shared/ui/mascot/Mascot'
import { PageLink } from '../../../shared/ui/pageLink/PageLink'

// The closing section: the mascot's 45-second intro video (portrait) beside a friendly line and
// the way into the app. The video loads only its first frame until played.
export function IntroVideo({ appPath, onGo }: { appPath: string; onGo: () => void }) {
  const { t } = useTranslation()
  return (
    <section className="lp-intro" id="lp-video" aria-labelledby="lp-intro-title">
      <div className="lp-intro-copy">
        <h2 id="lp-intro-title">
          <Trans i18nKey="landing.intro.title" components={{ br: <br /> }} />
        </h2>
        <p>{t('landing.intro.text')}</p>
        <PageLink className="primary lp-btn" href={appPath} onGo={onGo}>
          {t('landing.intro.cta')}
        </PageLink>
      </div>
      <div className="lp-intro-video">
        <span className="lp-say-play" aria-hidden="true">
          {t('landing.intro.pressPlay')}
        </span>
        <span className="lp-video-mascot" aria-hidden="true">
          <Mascot size={110} grin watch />
        </span>
        <video src="/landing/weathergen-intro.mp4#t=1" controls playsInline preload="metadata" aria-label={t('landing.intro.video')} />
      </div>
    </section>
  )
}
