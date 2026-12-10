import { useState, type DragEvent, type PointerEvent } from 'react'
import './dropZone.css'

// Lets an element take files dragged onto it. `dragging` is true while files hover over it.
export function useFileDrop(onFiles: (files: File[]) => void) {
  const [dragging, setDragging] = useState(false)
  const hasFiles = (e: DragEvent) => Array.from(e.dataTransfer?.types ?? []).includes('Files')
  return {
    dragging,
    dropProps: {
      onDragOver: (e: DragEvent) => {
        if (!hasFiles(e)) return
        e.preventDefault()
        e.dataTransfer.dropEffect = 'copy'
        setDragging(true)
      },
      onDragLeave: (e: DragEvent) => {
        // leaving for a child element is not leaving
        if (!e.currentTarget.contains(e.relatedTarget as Node | null)) setDragging(false)
      },
      onDrop: (e: DragEvent) => {
        if (!hasFiles(e)) return
        e.preventDefault()
        setDragging(false)
        onFiles(Array.from(e.dataTransfer.files))
      },
    },
  }
}

export const isImage = (f: File) => f.type.startsWith('image/') || /\.(jpe?g|png|webp)$/i.test(f.name)
export const isJson = (f: File) => f.type === 'application/json' || /\.json$/i.test(f.name)

// A drop zone pointed at with a mouse (not touch or a pen): it wakes up like with files over it.
export function useZoneHover() {
  const [hovered, setHovered] = useState(false)
  return {
    hovered,
    hoverProps: {
      onPointerEnter: (e: PointerEvent) => setHovered(e.pointerType === 'mouse'),
      onPointerLeave: () => setHovered(false),
    },
  }
}
