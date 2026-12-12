import type { Ref } from 'react'
import { useTranslation } from 'react-i18next'
import { useZoneHover } from '../../../shared/ui/fileDrop/useFileDrop'
import { Mascot } from '../../../shared/ui/mascot/Mascot'

// The hidden file picker of the import zone and its tile: photos, and a labels .json.
export function FilesInput({ label, photosOnly, onFiles }: { label: string; photosOnly?: boolean; onFiles: (files: File[]) => void }) {
  return (
    <input
      className="visually-hidden"
      type="file"
      accept={photosOnly ? 'image/*' : 'image/*,.json,application/json'}
      multiple
      aria-label={label}
      onChange={(e) => {
        onFiles(Array.from(e.target.files ?? []))
        e.target.value = ''
      }}
    />
  )
}

// The import zone, shrunk to a tile of the photo grid or of the running batch's photos.
// It looks like the zone, and wakes up like it: pointed at, or with files held over the card.
export function AddTile({
  label,
  photosOnly,
  dragging = false,
  onFiles,
  ref,
}: {
  label?: string
  photosOnly?: boolean // a running batch keeps the labels it started with
  dragging?: boolean
  onFiles: (files: File[]) => void
  ref?: Ref<HTMLLabelElement>
}) {
  const { t } = useTranslation()
  const { hovered, hoverProps } = useZoneHover()
  return (
    <li className="photo-add">
      <label ref={ref} className={`empty drop-zone${dragging ? ' over' : hovered ? ' hovered' : ''}`} {...hoverProps}>
        <FilesInput label={label ?? t('batch.add.label')} photosOnly={photosOnly} onFiles={onFiles} />
        <Mascot size={34} grin={dragging || hovered} />
        {dragging ? t('batch.add.letGo') : t('batch.add.label')}
      </label>
    </li>
  )
}
