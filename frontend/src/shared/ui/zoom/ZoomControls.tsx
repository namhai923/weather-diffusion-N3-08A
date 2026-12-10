import { MAX_ZOOM, ZOOM_STEP, type Zoom } from './useZoom'
import './zoom.css'

// The − 100% + pill of a zoomed picture; the number fits it again.
export function ZoomControls({ zoom }: { zoom: Zoom }) {
  return (
    <div className="zoom-controls" role="group" aria-label="Zoom">
      <button
        type="button"
        aria-label="Zoom out"
        title="Zoom out (−)"
        disabled={!zoom.zoomed}
        onClick={() => zoom.zoomBy(1 / ZOOM_STEP)}
      >
        −
      </button>
      <button type="button" className="zoom-level" title="Fit the image (0)" aria-label="Fit the image" onClick={zoom.fit}>
        {Math.round(zoom.view.s * 100)}%
      </button>
      <button
        type="button"
        aria-label="Zoom in"
        title="Zoom in (+)"
        disabled={zoom.view.s >= MAX_ZOOM}
        onClick={() => zoom.zoomBy(ZOOM_STEP)}
      >
        +
      </button>
    </div>
  )
}
