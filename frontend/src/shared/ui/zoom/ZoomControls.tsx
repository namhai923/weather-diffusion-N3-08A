import { useTranslation } from 'react-i18next'
import { MAX_ZOOM, ZOOM_STEP, type Zoom } from './useZoom'
import './zoom.css'

// The − 100% + pill of a zoomed picture; the number fits it again.
export function ZoomControls({ zoom }: { zoom: Zoom }) {
  const { t } = useTranslation()
  return (
    <div className="zoom-controls" role="group" aria-label={t('common.zoom.group')}>
      <button
        type="button"
        aria-label={t('common.zoom.out')}
        title={t('common.zoom.outTitle')}
        disabled={!zoom.zoomed}
        onClick={() => zoom.zoomBy(1 / ZOOM_STEP)}
      >
        −
      </button>
      <button type="button" className="zoom-level" title={t('common.zoom.fitTitle')} aria-label={t('common.zoom.fit')} onClick={zoom.fit}>
        {Math.round(zoom.view.s * 100)}%
      </button>
      <button
        type="button"
        aria-label={t('common.zoom.in')}
        title={t('common.zoom.inTitle')}
        disabled={zoom.view.s >= MAX_ZOOM}
        onClick={() => zoom.zoomBy(ZOOM_STEP)}
      >
        +
      </button>
    </div>
  )
}
