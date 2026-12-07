import { useState } from 'react'
import type { Box, CheckedObject, LabeledBox } from './api'

type ImageWithBoxesProps = {
  src: string
  alt: string
  boxes: readonly (Box | LabeledBox)[]
  checkedObjects?: readonly CheckedObject[]
}

export function ImageWithBoxes({ src, alt, boxes, checkedObjects }: ImageWithBoxesProps) {
  const [loaded, setLoaded] = useState<{ src: string; width: number; height: number }>()
  const size = loaded?.src === src && loaded.width > 0 && loaded.height > 0 ? loaded : null
  const checks = new Map(checkedObjects?.map((object) => [object.index, object.kept]))

  return (
    <div className="boxed-image">
      <img
        src={src}
        alt={alt}
        onLoad={({ currentTarget }) =>
          setLoaded({ src, width: currentTarget.naturalWidth, height: currentTarget.naturalHeight })
        }
      />
      {size && boxes.length > 0 && (
        <svg
          className="overlay"
          viewBox={`0 0 ${size.width} ${size.height}`}
          aria-hidden="true"
        >
          {boxes.map((label, index) => {
            const [x1, y1, x2, y2] = Array.isArray(label) ? label : label.box
            const category = Array.isArray(label) ? undefined : label.category
            const kept = checks.get(index)
            const status = kept === undefined ? 'label' : kept ? 'kept' : 'lost'
            const fontSize = size.width / 48

            return (
              <g key={index} className={status}>
                <rect x={x1} y={y1} width={x2 - x1} height={y2 - y1} />
                {category && (
                  <text x={Math.max(0, x1) + 4} y={Math.max(fontSize, y1 - 4)} fontSize={fontSize}>
                    {category}
                  </text>
                )}
              </g>
            )
          })}
        </svg>
      )}
    </div>
  )
}
