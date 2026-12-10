import { DownloadIcon } from '../icons/icons'
import './download.css'

// The round orange download arrow: bobs on hover, drops into its tray on press.
export function DownloadLink({ image, name, label, className }: { image: string; name: string; label: string; className?: string }) {
  return (
    <a
      className={`download-link${className ? ` ${className}` : ''}`}
      href={`data:image/jpeg;base64,${image}`}
      download={`${name}.jpg`}
      aria-label={label}
      title={label}
    >
      <DownloadIcon />
    </a>
  )
}
