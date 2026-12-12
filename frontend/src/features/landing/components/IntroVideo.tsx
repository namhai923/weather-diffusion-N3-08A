import { Mascot } from '../../../shared/ui/mascot/Mascot'
import { PageLink } from '../../../shared/ui/pageLink/PageLink'

// The closing section: the mascot's 45-second intro video (portrait) beside a friendly line and
// the way into the app. The video loads only its first frame until played.
export function IntroVideo({ appPath, onGo }: { appPath: string; onGo: () => void }) {
  return (
    <section className="lp-intro" aria-labelledby="lp-intro-title">
      <div className="lp-intro-copy">
        <h2 id="lp-intro-title">
          Same street.
          <br />
          Any weather.
        </h2>
        <p>Hi, I’m the WeatherGen cloud! Give me 45 seconds and I’ll show you how I change the weather and keep an eye on your labels.</p>
        <PageLink className="primary lp-btn" href={appPath} onGo={onGo}>
          Try it on your photo
        </PageLink>
      </div>
      <div className="lp-intro-video">
        <span className="lp-say-play" aria-hidden="true">
          Press play!
        </span>
        <span className="lp-video-mascot" aria-hidden="true">
          <Mascot size={110} grin watch />
        </span>
        <video src="/landing/weathergen-intro.mp4#t=1" controls playsInline preload="metadata" aria-label="WeatherGen in 45 seconds" />
      </div>
    </section>
  )
}
